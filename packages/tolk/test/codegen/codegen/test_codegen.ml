open Windtrap
open Tolk

(* The host's target, as the engine gives it. *)
let host_target () = Run.target Rig.host
let rejects f = raises_match (Exn.invalid_arg ?sub:None) f
let is = Ops.is

(* Two graphs are the same when their texts are, and a failure is the diff of
   the texts. *)
let same_graph ?msg expected actual =
  equal ?msg text (Graph.to_string expected) (Graph.to_string actual)

let kernel_info u =
  match Ops.arg u with
  | Kernel k -> k
  | _ -> invalid_arg "a kernel's sink holds its kernel information"

let first n u = Ops.replace u ~src:(List.filteri (fun i _ -> i < n) (Ops.src u))

(* The source of the program [prg]. *)
let source prg =
  List.find_map
    (fun u ->
      match (Ops.op u, Ops.arg u) with
      | Source, String text -> Some text
      | _ -> None)
    (Ops.toposort ~calls:Enter prg)
  |> require_some

(* Targets *)

let target device renderer arch =
  { Helpers.Target.empty with device; renderer; arch }

(* The goldens record no binary: a program's binary is its source's bytes. *)
let uncompiled = Renderer.Compiler.v Fun.id

(* A target's renderer, made without its toolchain, with [compiler]. *)
let renderer_for ?(compiler = uncompiled) t =
  Renderer.with_compiler compiler (Cstyle.without_compiler t)

(* The renderer of the tests that read or count sources, whatever their
   language. *)
let sm_89_target = target "CUDA" "CUDA" "sm_89"
let sm_89 = renderer_for sm_89_target

(* A host's, whichever machine runs the test. *)
let x86 = Kernel_calls.host
let metal_target = target "METAL" "METAL" "Apple9"
let metal () = renderer_for metal_target

(* Cases *)

(* The cases of cases.golden compile the kernels of kernels.golden, each for a
   target and under settings. The kernels of owned_kernels.tolk are three of
   LLaMA's, which upstream's heuristic does not produce; owned_cases.tolk lists
   their cases, numbering them after kernels.golden's. *)
let kernels =
  lazy
    (Array.of_list
       (Ops.src (Golden.sink "kernels.golden")
       @ Ops.src (Golden.sink "owned_kernels.golden")))

let rows = Golden.rows "cases.golden" @ Golden.rows "owned_cases.golden"
let row_named name = List.find (fun row -> row "name" = name) rows
let kernel row = (Lazy.force kernels).(int_of_string (row "kernel"))
let kernel_of name = kernel (row_named name)

let renderer_of_row row =
  Kernel_opts.target_of_cell (row "setting")
    (Kernel_opts.unstaged
       (renderer_for (target (row "device") (row "renderer") (row "arch"))))

(* The goldens name kernels without colour. *)
let under row f =
  Setting.context
    (B (Setting.no_color, true) :: Kernel_opts.settings_of_cell (row "setting"))
    f

let optimize k =
  match Ops.arg k with Kernel { optimized; _ } -> not optimized | _ -> true

let lower row k =
  under row (fun () ->
      Codegen.full_rewrite_to_sink ~optimize:(optimize k) k
        (renderer_of_row row))

(* Each row's lowered kernel, made once by the tests that read it. *)
let lowerings = Hashtbl.create 64

let lowered row =
  match Hashtbl.find_opt lowerings (row "name") with
  | Some u -> u
  | None ->
      let u = lower row (kernel row) in
      Hashtbl.add lowerings (row "name") u;
      u

let program row =
  under row (fun () -> Codegen.to_program (kernel row) (renderer_of_row row))

(* Every float sum of a lowered kernel past 256 terms a thread is in blocks, or
   one of the exceptions the lowering states. *)
let blocked row =
  let k = kernel row and ren = renderer_of_row row in
  under row (fun () ->
      let sink = Codegen.blocked_sums ~optimize:(optimize k) k ren in
      let left =
        List.map (Format.asprintf "%a" Ops.pp) (Codegen.unblocked ren sink)
      in
      equal ~msg:"sums left in one chain" (list string) [] left)

(* A float32 sum of 480 terms a row, unrolled by 32 then 3: 96 lanes a trip over
   5 trips. The lanes leave room for 2 trips a block, and no divisor of 5 above
   1 fits it, so the blocks take 2, 2 and 1. A block of 1 trip would be the
   range itself, whose split would contain itself. *)
let odd_trips_sum =
  let rows = 4 and terms = 480 in
  let c = Shape.param ~shape:[ Ops.Int rows ] 0 Float32
  and a = Shape.param ~shape:[ Ops.Int (rows * terms) ] 1 Float32 in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ]
  and r = Ops.range ~axis_type:Weak (Int terms) [ 1 ] in
  let sum = Ops.reduce (Ops.index a [ (i * int terms) + r ]) Add [ r ] in
  let unroll amount =
    Opt.Split { axis = 1; amount; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ unroll 32; unroll 3 ] ())
    [ Ops.end_ (Ops.store (Ops.index c [ i ]) sum) [ i ] ]

let odd_trips () =
  let sink = Codegen.blocked_sums odd_trips_sum x86 in
  let left =
    List.map (Format.asprintf "%a" Ops.pp) (Codegen.unblocked x86 sink)
  in
  equal ~msg:"sums left in one chain" (list string) [] left;
  ignore (Codegen.full_rewrite_to_sink odd_trips_sum x86)

(* A dense MXFP4 product, Stage's [dense_kernel]: [t] rows of bfloat16 by [n]
   rows of [k] codes, two a byte, with an e8m0 scale per 32. *)
let mxfp4_product ~t ~k ~n =
  let decode c =
    let open Ops.O in
    let m = c land int 1 and e = (c lsr int 1) land int 3 in
    let quarters =
      Ops.where (Ops.eq e (int 0)) (m * int 2) ((m + int 2) lsl e)
    in
    let v = Ops.cast quarters Float32 * Ops.float ~dtype:Float32 0.25 in
    Ops.where (Ops.eq (c lsr int 3) (int 1)) (Ops.neg v) v
  in
  let halves = k / 2 and scaled = k / 32 in
  let c = Shape.param ~shape:[ Ops.Int (t * n) ] 0 Float32
  and x = Shape.param ~shape:[ Ops.Int (t * k) ] 1 Bfloat16
  and codes = Shape.param ~shape:[ Ops.Int (n * halves) ] 2 Uint8
  and scales = Shape.param ~shape:[ Ops.Int (n * scaled) ] 3 Uint8 in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int t) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and r = Ops.range ~axis_type:Weak (Int k) [ 2 ] in
  let code =
    Ops.cast (Ops.index codes [ (j * int halves) + (r // int 2) ]) Weak_int
  in
  let nibble = (code lsr (r % int 2 * int 4)) land int 15 in
  let bits =
    Ops.cast (Ops.index scales [ (j * int scaled) + (r // int 32) ]) Uint32
  in
  let scale = Ops.bitcast (bits lsl Ops.int ~dtype:Uint32 23) Float32 in
  let w = Ops.cast (decode nibble * scale) Bfloat16 in
  let sum =
    Ops.reduce
      (Ops.cast (Ops.index x [ (i * int k) + r ]) Float32 * Ops.cast w Float32)
      Add [ r ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index c [ (i * int n) + j ]) sum) [ i; j ] ]

(* Accesses of memory

   [c = dt (Σ_r float32 (dt a.(i, r)) * float32 (dt b.(r, j)))] of [a] of [m] by
   [k] and [b] of [k] by [n], of [src]: as rune lowers [Nx.matmul (Nx.cast dt a)
   (Nx.cast dt b)]. *)
let cast_product ~src ~dt ~m ~k ~n =
  let c = Shape.param ~shape:[ Ops.Int (m * n) ] 0 dt
  and a = Shape.param ~shape:[ Ops.Int (m * k) ] 1 src
  and b = Shape.param ~shape:[ Ops.Int (k * n) ] 2 src in
  let open Ops.O in
  let r = Ops.range ~axis_type:Weak (Int k) [ 0 ]
  and i = Ops.range ~axis_type:Weak (Int m) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let at x idx =
    let v = Ops.index x [ idx ] in
    Ops.cast (if Dtype.equal src dt then v else Ops.cast v dt) Float32
  in
  let sum =
    Ops.reduce (at a ((i * int k) + r) * at b ((r * int n) + j)) Add [ r ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store (Ops.index c [ (i * int n) + j ]) (Ops.cast sum dt))
        [ i; j ];
    ]

(* Whether [u] is the range of a branch, which counts no trips. *)
let is_branch u = Option.is_some (Isa.branch_condition u)

(* The variable of [slot] among [uops]. *)
let variable_of uops slot =
  List.find
    (fun u ->
      Shape.is_variable u
      && match Ops.arg u with Param p -> p.slot = slot | _ -> false)
    uops

(* The accesses of memory of the lowered kernel [sink] past their buffer where
   their gates hold, at each trip of its loops, for each thread of the first
   workgroup and of the last, as a GPU runs them: each instruction's first, as
   its operation, the buffer and the element. A copy into shared memory accesses
   global memory through its load. A split kernel runs the block of its whole
   loop, and a loop that a value read from memory bounds its most trips. *)
let strays sink =
  let lines = Linearizer.linearize sink in
  let whole =
    match (kernel_info sink).split with
    | None -> []
    | Some s ->
        let n = Shape.sym_infer s.iterations [] in
        [ (variable_of lines s.lo, 0); (variable_of lines s.hi, n) ]
  in
  let threads =
    List.fold_left
      (fun envs u ->
        match (Ops.op u, Ops.arg u) with
        | Op.Special, String name ->
            let last = Thread_runs.extent u - 1 in
            let values =
              if name.[0] = 'l' then List.init (last + 1) Fun.id
              else List.sort_uniq Int.compare [ 0; last ]
            in
            List.concat_map
              (fun env -> List.map (fun v -> (u, v) :: env) values)
              envs
        | _ -> envs)
      [ whole ] lines
  in
  let load u =
    match (Ops.op u, Ops.src u) with
    | Op.Load, [ at ] -> [ (at, None) ]
    | Op.Load, at :: _ :: gate :: _ -> [ (at, Some gate) ]
    | _ -> []
  in
  let accesses u =
    match (Ops.op u, Ops.src u) with
    | Op.Store, at :: v :: rest -> (at, List.nth_opt rest 0) :: load v
    | _ -> load u
  in
  let past env guards (at, gate) =
    let buf = Ops.nth at 0 and value = Thread_runs.value env in
    let int_at u =
      match value u with
      | Some n -> n
      | None -> failf "an address computes %s" (Op.name (Ops.op u))
    in
    let gate = Option.map (fun g -> Thread_runs.Holds g) gate in
    (* a gate or a bound that reads memory may let the access through *)
    if Thread_runs.runs value (Option.to_list gate @ guards) = Some false then
      None
    else
      let first, count =
        match (Ops.op at, Ops.src at) with
        | Op.Shrink, [ _; o; n ] -> (int_at o, int_at n)
        | _ -> (int_at (Ops.nth at 1), 1)
      in
      if first >= 0 && first + count <= Shape.max_numel buf then None
      else
        let name =
          match (Ops.arg buf, Ops.addrspace buf) with
          | Param p, _ -> Printf.sprintf "slot %d" p.slot
          | _, Some Dtype.Local -> "a shared buffer"
          | _ -> "a register buffer"
        in
        Some (Printf.sprintf "%s at element %d" name first)
  in
  let found = ref [] in
  let trips r = List.init (Thread_runs.extent r) Fun.id in
  Thread_runs.iter ~trips lines (fun { u; trips; guards; _ } ->
      let at env = List.find_map (past (trips @ env) guards) (accesses u) in
      match List.find_map at threads with
      | Some where -> found := (Op.name (Ops.op u) ^ " of " ^ where) :: !found
      | None -> ());
  List.rev !found

(* On sm_89 a product over [K = 440] pads its core's [K] to 448, 14 trips of 32
   that copy the next trip's tiles in two stages, the last trip's gated off. The
   padded trip's reads of shared memory are gated by the trip too, and their
   slot is ordered after those copies: the reads' gate assumed in their slot,
   the copies of rows 448-471 of [b] would run ungated, past its 440 rows. A
   float32 [b] of 1320 columns, cast to bfloat16, is the GPU lane's product,
   which faulted on NV; a float16 one of 1792 columns reads past [b] where its
   float32 twin does not. *)
let staged_cast_product ~src ~n () =
  let k = cast_product ~src ~dt:Bfloat16 ~m:16384 ~k:440 ~n in
  equal (list string) [] (strays (Codegen.full_rewrite_to_sink k sm_89))

(* The ranges of [sink]'s sums in blocks, each as the range over its blocks and
   the range of a block, whose identity is the first's with [256], the most
   terms of a running sum, after it. *)
let blocks_of sink =
  let ranges = List.filter (is Op.Range) (Ops.toposort ~calls:Skip sink) in
  let over b =
    List.find_opt (fun o -> Ops.axis_id o @ [ 256 ] = Ops.axis_id b) ranges
  in
  List.filter_map (fun b -> Option.map (fun o -> (o, b)) (over b)) ranges

(* A sum of 600 terms whose terms each hold the sum of a row of 700. *)
let sum_in_a_sum () =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 4 ] 0 Float32
  and a = Shape.param ~shape:[ Int 600 ] 1 Float32
  and b = Shape.param ~shape:[ Int 2800 ] 2 Float32 in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ]
  and r = Ops.range ~axis_type:Weak (Int 600) [ 1 ]
  and s = Ops.range ~axis_type:Weak (Int 700) [ 2 ] in
  let scale = Ops.reduce (Ops.index b [ (i * int 700) + s ]) Add [ s ] in
  let sum = Ops.reduce (Ops.index a [ r ] * scale) Add [ r ] in
  let k =
    Ops.sink ~kernel:(Ops.kernel_info ())
      [ Ops.end_ (Ops.store (Ops.index out [ i ]) sum) [ i ] ]
  in
  let sink = Codegen.blocked_sums k x86 in
  equal ~msg:"blocks" Windtrap.int 2 (List.length (blocks_of sink));
  equal ~msg:"sums left in one chain" (list Uops.uop) []
    (Codegen.unblocked x86 sink)

(* Sums whose trips their blocks do not divide: the last one runs the trips left
   on the host and is padded on a GPU, whose padded trips read nothing. Each
   reads a buffer that holds its range's trips alone. *)
let short_block (k, ren) =
  let sink = Codegen.full_rewrite_to_sink k ren in
  not_equal (list (pair Uops.uop Uops.uop)) ~msg:"blocks" [] (blocks_of sink);
  equal (list string) [] (strays sink)

(* The host decodes a panel of 12032 codes' values, 8 rows of [K = 1504], where
   several row tiles read it, as 16 rows make. *)
let short_blocks =
  [
    ("a host's parameter", fun () -> (odd_trips_sum, x86));
    ( "a tile of scales held in shared memory, on sm_89",
      fun () -> (mxfp4_product ~t:64 ~k:704 ~n:128, sm_89) );
    ( "a host's panel of decoded codes",
      fun () -> (mxfp4_product ~t:16 ~k:1504 ~n:8, x86) );
  ]

(* [out[i, j] = if i < 4 && b[i, j] < 40 then y[i] else 5] for [i] and [j] below
   8, where [b] has 4 rows and each row is read whole: the comparison reads [b]
   on every trip, and only its own gate keeps it to the rows there are. *)
let compared_rows () =
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 8) [ 1 ] in
  let at slot n i =
    Ops.index (Shape.param ~shape:[ Int n ] slot Float32) [ i ]
  in
  let cell = (i * int 8) + j and inside = i < int 4 in
  let b = at 1 32 (Shape.valid cell inside) in
  let chosen = Ops.where (inside land (b < float 40.)) (at 2 8 i) (float 5.) in
  let columns =
    Opt.Split { axis = 1; amount = 8; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ columns ] ())
    [ Ops.end_ (Ops.store (at 0 64 cell) chosen) [ i; j ] ]

(* The golden of a case is a sink of the lowered kernel and the program, less
   its binary. *)
let recorded row = Golden.sink (row "name" ^ ".golden")
let recorded_lowering row = Ops.nth (recorded row) 0
let recorded_program row = Ops.nth (recorded row) 1

(* A case's kernel with the optimisations its golden states, to compare with
   that golden. Which ones tolk takes instead, [plans] holds. The tests that
   read no golden lower a kernel by tolk's own choice, and so does a case that
   [-u] records first. *)
let planned row =
  let k = kernel row in
  match Ops.arg k with
  | Kernel
      ({ opts_to_apply = None; applied_opts = []; optimized = false; _ } as info)
    -> (
      match kernel_info (recorded_lowering row) with
      | exception Sys_error _ when Golden.updating -> k
      | { applied_opts; _ } ->
          Ops.replace k
            ~arg:(Kernel { info with opts_to_apply = Some applied_opts }))
  | _ -> k

let lowering_as_planned row = lower row (planned row)

(* The program of a case, its instructions of equal priority in topological
   order, as tinygrad lists them (D468). *)
let program_as_recorded row =
  Setting.context
    [ B (Setting.tuple_order, false) ]
    (fun () ->
      under row (fun () ->
          Codegen.to_program (planned row) (renderer_of_row row)))

let compiles row = row "outcome" = "ok"

(* Whether a golden states what the case compiles to: a GPU's. The host's cases
   give the laws their kernels. *)
let is_recorded row = compiles row && row "target" <> "clang"

(* A test of each row [only] keeps, named after the row. *)
let per_row ?(only = fun _ -> true) check =
  List.filter_map
    (fun row ->
      if only row then Some (test (row "name") (fun () -> check row)) else None)
    rows

(* The cases that tolk's own choice optimises otherwise than their goldens, or
   that have none, and what each takes. *)
let plans () =
  let applied kernel = (kernel_info kernel).applied_opts in
  let line row =
    let theirs =
      match Golden.upstream (row "name" ^ ".golden") with
      | exception Sys_error _ -> []
      | golden -> applied (Ops.nth golden 0)
    and own = applied (lowered row) in
    if own = theirs then None
    else
      let opts = List.map (Format.asprintf "%a" Opt.pp) own in
      Some (String.concat " " (row "name" :: opts))
  in
  String.concat "\n" (List.filter_map line (List.filter is_recorded rows))

(* An emulated float8 converts as IEEE does, where the goldens' programs
   saturate and flush (D9, D508), so these programs' graphs differ from their
   goldens' in their conversions; `values on the host` pins what they
   compute. *)
let emulated_fp8 = [ "fp8_metal"; "fp8_hip" ]
let d9 row = List.mem (row "name") emulated_fp8

(* Stages *)

let lowers_as_recorded row =
  same_graph (recorded_lowering row) (lowering_as_planned row)

let program_info u =
  match Ops.arg u with
  | Program _ as arg -> Format.asprintf "%a" Ops.pp_arg arg
  | _ -> invalid_arg "a program holds its program information"

let estimates_of p =
  match (kernel_info (Ops.nth p 0)).estimates with
  | Some e -> Format.asprintf "%a" Ops.pp_estimates e
  | None -> "none"

(* A program is compared without its binary, and without its lowered sink's
   graph, which the lowering rows compare; its source is compared apart. *)
let programs_as_recorded row =
  let recorded = recorded_program row and made = program_as_recorded row in
  same_graph ~msg:"instructions" (Ops.nth recorded 1) (Ops.nth made 1);
  equal string ~msg:"argument" (program_info recorded) (program_info made);
  equal string ~msg:"estimates" (estimates_of recorded) (estimates_of made)

let launches_as_recorded row =
  equal string
    (program_info (recorded_program row))
    (program_info (program_as_recorded row))

(* A narrowed program's source is its golden's for its instructions with the
   casts that narrow, <name>_narrowed. *)
let writes_as_recorded row =
  equal text (source (recorded_program row)) (source (program_as_recorded row))

let sources =
  List.filter_map
    (fun row ->
      if (not (is_recorded row)) || d9 row then None
      else
        let t =
          if row "narrowed" = "True" then
            Golden.text
              (row "name" ^ "_narrowed.golden")
              (fun () -> source (program_as_recorded row))
          else test (row "name") (fun () -> writes_as_recorded row)
        in
        Some t)
    rows

let refuses_with_its_reason row =
  let message =
    String.sub (row "outcome") 16 (String.length (row "outcome") - 16)
  in
  raises_match
    (function Invalid_argument m -> String.equal m message | _ -> false)
    (fun () -> program row)

(* Under [-u], the whole recorded output of a case: its lowered kernel and its
   program less its binary. *)
let recorded_outputs =
  if not Golden.updating then []
  else
    [
      group "recorded output"
        (List.filter_map
           (fun row ->
             if not (is_recorded row) then None
             else
               Some
                 (Golden.graph
                    (row "name" ^ ".golden")
                    (fun () ->
                      Ops.sink
                        [
                          lowering_as_planned row;
                          first 3 (program_as_recorded row);
                        ])))
           rows);
    ]

let stages =
  group "recorded kernels"
    [
      group
        "full_rewrite_to_sink lowers each recorded kernel as its golden states"
        (per_row
           ~only:(fun row -> is_recorded row && not (d9 row))
           lowers_as_recorded);
      group
        "to_program makes each recorded kernel's instructions, argument and \
         estimates as its golden states"
        (per_row
           ~only:(fun row -> is_recorded row && not (d9 row))
           programs_as_recorded);
      group
        "to_program writes each recorded kernel's source as its golden states"
        sources;
      group "every long float sum is in blocks of 256 terms"
        (test "96 lanes over 5 trips run in blocks of 2 trips" odd_trips
        :: test "two sums, one in the terms of the other" sum_in_a_sum
        :: per_row ~only:compiles blocked);
      group "every access of memory is gated or within its buffer"
        [
          cases "a sum whose last block is short, reading" ~id:fst short_blocks
            (fun (_, k) -> short_block (k ()));
          test "rows compared under the gate they are read under" (fun () ->
              equal (list string) []
                (strays (Codegen.full_rewrite_to_sink (compared_rows ()) x86)));
          test "a staged product of float32 cast to bfloat16 over K = 440"
            (staged_cast_product ~src:Float32 ~n:1320);
          test "a staged product of float16 cast to bfloat16 over K = 440"
            (staged_cast_product ~src:Float16 ~n:1792);
        ];
      group "an emulated float8 program's argument is as its golden states"
        (per_row ~only:d9 launches_as_recorded);
      group
        "an optimisation that does not apply raises Invalid_argument with its \
         reason"
        (per_row ~only:(fun row -> not (compiles row)) refuses_with_its_reason);
    ]

(* Values *)

let bound k =
  List.map
    (fun (name, v) -> (name, `Int (Bigint.of_int v)))
    (Kernel_opts.variables k)

(* The interpreter's writes of the lowered sink, from the storage and variables
   that [Kernel_opts.writes] gives the kernel; a split kernel runs the block of
   its whole loop. *)
let keeps_writes row =
  let k = kernel row and u = lowered row in
  let stored l = List.map (fun (slot, i, v) -> (slot, i, Run.stored v)) l in
  let whole =
    match (kernel_info u).split with
    | None -> []
    | Some s ->
        let name slot =
          Ops.expr (variable_of (Ops.toposort ~calls:Enter u) slot)
        in
        let hi = Shape.sym_infer s.iterations (Kernel_opts.variables k) in
        [ (name s.lo, `Int Bigint.zero); (name s.hi, `Int (Bigint.of_int hi)) ]
  in
  let buffers =
    List.map
      (fun (slot, l) -> (slot, Array.map Run.stored l))
      (Kernel_opts.inputs k)
  in
  equal (list Kernel_opts.write)
    (stored (Kernel_opts.writes k))
    (Interpreter.writes ~vars:(whole @ bound k) ~buffers u)

(* The kernels that lower to stores alone, but that the interpreter does not
   read, each with its reason. *)
let not_interpreted =
  let fdiv = "divides with Ops.FDIV, which the interpreter does not compute" in
  let accumulates = "accumulates in storage of its own, Ops.ALLOC and AFTER" in
  let orders = "orders its accesses with Ops.AFTER" in
  let buffers = "holds storage of its own, Ops.BUFFER" in
  List.map
    (fun case -> (case, accumulates))
    [
      "sum";
      "sum_all";
      "readout";
      "matmul_half";
      "matmul_half_tile";
      "matmul_bf16_tile";
      "cumsum";
      "conv";
      "ffn";
      "symbolic_sum";
      "sum_acc_bool";
      "sum_acc_short";
      "sum_acc_half";
      "sum_acc_bf16";
      "matmul_acc_half";
      "upcast_with_locals";
      "rewrite_reduction";
      "two_nested_range";
      "three_nested_range";
      "range_outer_op_before_phi_nested_range";
      "sum_reduce";
      "max_reduce";
      "dot_product";
      "uniform_gate_reduce";
      "uniform_gate_store";
      "parallel_reduce";
      "linearizer_fail_1";
      "shared_reduce_range";
      "shared_reduce_ranges";
      "invalid_lanes";
      "reg_stage_then_reduce";
      "sum_unroll";
      "matmul_opts";
      "matmul_noopt";
      "rewrite_reduction_opts";
      "matmul_noopt_setting";
      "matmul_half_no_tc";
    ]
  @ List.map
      (fun case -> (case, orders))
      [
        "max_pool";
        "outer";
        "transpose";
        "triu";
        "triu_noopt";
        "dependent_loop_bound";
        "custom_sum";
        "custom_gemm";
      ]
  @ List.map
      (fun case -> (case, buffers))
      [
        "slice_sum";
        "simple_qkv";
        "reg_placeholder_then_reduce";
        "split_range_id_free_of_loop";
      ]
  @ [
      ("softmax", fdiv);
      ("exp_log", fdiv);
      ("pow", fdiv);
      ("rmsnorm", fdiv);
      ("layernorm", fdiv);
      ("attention", fdiv);
      ("llama_ffn_gate", fdiv);
      ("llama_vector_scale", fdiv);
      ( "threefry",
        "computes Ops.THREEFRY, which the interpreter does not compute" );
      ("custom_eye", "stores through two indices");
      ("flip_contract", "stores through two indices");
      ("fp8", "reads its float8 storage as bytes");
      ("comparison_extrema", "reads a scalar parameter");
      ( "where_fold",
        "writes the element it reads, and the lowered kernel skips the store \
         of the value the element holds" );
      ("long_emulated", "reads its 64-bit storage as pairs of 32-bit words");
    ]
  @ List.map
      (fun case -> (case, "takes long to interpret"))
      [
        "add_big";
        "big_sum";
        "matmul_big";
        "matmul_half_big";
        "matvec";
        "conv_big";
      ]

(* The host rows whose kernels the interpreter reads: those that lower to stores
   alone, on no storage of their own and no hardware index. *)
let interpreted row =
  row "target" = "clang"
  && compiles row
  && not (List.mem_assoc (row "case") not_interpreted)

let host = lazy (Run.renderer Rig.host)

(* The host's renderer to C, and the same renderer compiling nothing, for
   programs read and not run. *)
let host_clang = lazy (Run.clang ())

let host_uncompiled =
  lazy (renderer_for { (host_target ()) with renderer = "CLANG" })

(* [k] compiled for the host, whichever renderer it has, and [k] in C, compiled
   by nothing. A test of what a C program says and of what its kernel computes
   reads the second and runs the first. *)
let for_host k = Codegen.to_program k (Lazy.force host)
let in_c k = Codegen.to_program k (Lazy.force host_uncompiled)

(* The elements of each buffer that the run wrote: those it changed, and those
   the kernel writes ([expected]), whose values may equal what they held. *)
let written_by_run k ~expected outputs =
  let inputs = Kernel_opts.inputs k in
  let kernel_writes = Hashtbl.create (List.length expected) in
  List.iter (fun (s, j, _) -> Hashtbl.replace kernel_writes (s, j) ()) expected;
  List.concat_map
    (fun (slot, after) ->
      let before = List.assoc slot inputs in
      List.filteri
        (fun i _ ->
          (not (Testable.equal Dtypes.value before.(i) after.(i)))
          || Hashtbl.mem kernel_writes (slot, i))
        (Array.to_list (Array.mapi (fun i v -> (slot, i, v)) after)))
    outputs

(* The data type of each buffer, by slot. *)
let buffer_dtypes uops =
  List.filter_map
    (fun u ->
      match (Ops.op u, Ops.arg u) with
      | Op.Param, Param { slot; dtype; _ }
        when slot >= 0 && Shape.max_shape u <> [] ->
          Some (slot, dtype)
      | _ -> None)
    uops

(* A buffer of a type the target emulates is stored as the bits of its values,
   little-endian, in the type that emulates it: a float8 as a byte, a long as
   two ints. *)
let bits dt v =
  match Dtype.bitcast dt (Dtype.unsigned dt) (Dtype.truncate dt v) with
  | `Int z -> z
  | _ -> invalid_arg "bits are an integer"

let words ~dt ~st v =
  let width = Dtype.bitsize st and z = bits dt v in
  List.init
    (Dtype.itemsize dt / Dtype.itemsize st)
    (fun i ->
      let word = Bigint.extract z (i * width) width in
      Dtype.bitcast (Dtype.unsigned st) st (`Int word))

let of_words ~dt ~st ws =
  let width = Dtype.bitsize st in
  let z =
    List.fold_left
      (fun (acc, i) w ->
        (Bigint.logor acc (Bigint.shift_left (bits st w) (i * width)), i + 1))
      (Bigint.zero, 0) ws
    |> fst
  in
  Dtype.bitcast (Dtype.unsigned dt) dt (`Int z)

(* A buffer the lowering left unread, as a load that folded away, is not
   bound. *)
let stored ~kernel ~program buffers =
  List.filter_map
    (fun (slot, values) ->
      let dt = List.assoc slot kernel in
      Option.map
        (fun st ->
          if Dtype.equal dt st then (slot, values)
          else
            ( slot,
              Array.of_list
                (List.concat_map (words ~dt ~st) (Array.to_list values)) ))
        (List.assoc_opt slot program))
    buffers

let read_back ~kernel ~program buffers =
  List.map
    (fun (slot, values) ->
      let dt = List.assoc slot kernel and st = List.assoc slot program in
      if Dtype.equal dt st then (slot, values)
      else
        let n = Dtype.itemsize dt / Dtype.itemsize st in
        ( slot,
          Array.init
            (Array.length values / n)
            (fun i ->
              of_words ~dt ~st (Array.to_list (Array.sub values (i * n) n))) ))
    buffers

let runs_as_interpreted name () =
  let row = row_named (name ^ "_clang") in
  let k = kernel row in
  let prg = under row (fun () -> Codegen.to_program k (Lazy.force host)) in
  let kernel = buffer_dtypes (Ops.toposort ~calls:Enter k)
  and program = buffer_dtypes (Shape.kernel_params prg) in
  let outputs =
    Run.on_host ~vars:(Kernel_opts.variables k) prg
      (stored ~kernel ~program (Kernel_opts.inputs k))
  in
  let expected = Kernel_opts.writes k in
  equal (list Kernel_opts.write) expected
    (written_by_run k ~expected (read_back ~kernel ~program outputs))

let run_on_host =
  [
    "add";
    "sum";
    "sum_all";
    "max";
    "matmul";
    "matmul_opts";
    "matmul_noopt";
    "sum_unroll";
    "pad";
    "where";
    "reduce_expand";
    "outer";
    "transpose";
    "flip";
    "cumsum";
    "conv";
    "idiv";
    "padto_idiv_upcast";
    "int8";
    "long";
    "long_emulated";
    "uint64";
    "bool_chain";
    "cast_half";
    "bf16";
    "fp8";
    "gated_store";
    "elementwise_add";
    "elementwise_int32";
    "elementwise_cast_f16";
    "sum_reduce";
    "max_reduce";
    "dot_product";
    "reduce_rows";
    "parallel_reduce";
    "two_outputs";
    "lorenz_fold";
    "no_optimize";
    "symbolic";
    "symbolic_sum";
    "zero_fold_upcast";
    "load_dedup_upcast";
    "reduce_upcast_unroll";
    "rewrite_reduction_opts";
    "linearizer_fail_1";
    "sum_acc_short";
    "sum_acc_half";
    "argmax";
    "triu";
    "triu_noopt";
    "where_fold";
  ]

let values =
  group "values"
    [
      group "the lowered sink writes what the kernel writes"
        (per_row ~only:interpreted keeps_writes);
      group "on the host, a program writes what its kernel writes"
        (List.map
           (fun name -> test name (runs_as_interpreted name))
           run_on_host);
    ]

(* Beam search *)

let upcast4 = Opt.Split { axis = 0; amount = 4; target = Upcast; top = false }
let add_kernel = lazy (kernel_of "add_clang")

let asking ?opts_to_apply ~beam k =
  Ops.replace k ~arg:(Kernel { (kernel_info k) with beam; opts_to_apply })

(* The samples of a kernel without scalars. *)
let no_scalars = { Codegen.args = []; vars = [] }

(* A beam search that records the widths it is asked for and upcasts. *)
let recording () =
  let asked = ref [] in
  let beam ~samples:_ w s =
    asked := w :: !asked;
    ignore (Result.get_ok (Postrange.Scheduler.apply_opt s upcast4));
    s
  in
  (asked, beam)

let searches_with_its_width () =
  let asked, beam = recording () in
  let searched =
    Codegen.full_rewrite_to_sink ~beam ~samples:no_scalars
      (asking ~beam:3 (Lazy.force add_kernel))
      sm_89
  in
  let listed =
    Codegen.full_rewrite_to_sink
      (asking ~opts_to_apply:[ upcast4 ] ~beam:0 (Lazy.force add_kernel))
      sm_89
  in
  equal (list int) ~msg:"the widths asked for" [ 3 ] !asked;
  equal (list Kernel_opts.opt) (kernel_info listed).applied_opts
    (kernel_info searched).applied_opts;
  same_graph (Ops.sink (Ops.src listed)) (Ops.sink (Ops.src searched))

let beam_search =
  group "beam search"
    [
      test "a kernel that asks for a beam of width w is optimised by beam w"
        searches_with_its_width;
      test
        "raises Invalid_argument when a kernel asks for a beam and none is \
         given" (fun () ->
          rejects (fun () ->
              Codegen.full_rewrite_to_sink
                (asking ~beam:3 (Lazy.force add_kernel))
                sm_89));
      test "to_program raises Invalid_argument when a kernel asks for a beam"
        (fun () ->
          rejects (fun () ->
              Codegen.to_program (asking ~beam:5 (Lazy.force add_kernel)) sm_89));
      test "a beam of width 1 is a search" (fun () ->
          let asked, beam = recording () in
          ignore
            (Codegen.full_rewrite_to_sink ~beam ~samples:no_scalars
               (asking ~beam:1 (Lazy.force add_kernel))
               sm_89);
          equal (list int) [ 1 ] !asked);
      test "a kernel that asks for no beam never searches" (fun () ->
          let asked, beam = recording () in
          ignore
            (Codegen.full_rewrite_to_sink ~beam ~samples:no_scalars
               (asking ~beam:0 (Lazy.force add_kernel))
               sm_89);
          equal (list int) [] !asked);
      test "the optimisations a kernel lists come before its beam" (fun () ->
          let asked, beam = recording () in
          ignore
            (Codegen.full_rewrite_to_sink ~beam ~samples:no_scalars
               (asking ~opts_to_apply:[] ~beam:3 (Lazy.force add_kernel))
               sm_89);
          equal (list int) [] !asked);
      test "an unoptimised kernel never searches" (fun () ->
          let asked, beam = recording () in
          ignore
            (Codegen.full_rewrite_to_sink ~optimize:false ~beam
               ~samples:no_scalars
               (asking ~beam:3 (Lazy.force add_kernel))
               sm_89);
          equal (list int) [] !asked);
      test "the search is given the samples" (fun () ->
          let given = ref [] in
          let samples = { Codegen.args = [ (3, -1) ]; vars = [ ("n", 7) ] } in
          let beam ~(samples : Codegen.samples) _ s =
            given := (samples.args, samples.vars) :: !given;
            s
          in
          ignore
            (Codegen.full_rewrite_to_sink ~beam ~samples
               (asking ~beam:2 (Lazy.force add_kernel))
               sm_89);
          equal
            (list (pair (list (pair int int)) (list (pair string int))))
            [ (samples.args, samples.vars) ]
            !given);
      test
        "raises Invalid_argument when a kernel asks for a beam and is given no \
         samples" (fun () ->
          let asked, beam = recording () in
          raises_match (Exn.invalid_arg ~sub:"no sample is given") (fun () ->
              Codegen.full_rewrite_to_sink ~beam
                (asking ~beam:3 (Lazy.force add_kernel))
                sm_89);
          equal (list int) ~msg:"the widths asked for" [] !asked);
    ]

(* Programs are kept *)

(* A kernel no other call compiles, even in a rerun of the suite: it stores a
   value of its own into 16 floats. *)
let fresh = Atomic.make 1000

let fresh_kernel ?opts_to_apply () =
  let value = Float.of_int (Atomic.fetch_and_add fresh 1) in
  let out = Shape.param ~shape:[ Int 16 ] 0 Float32 in
  let r = Ops.range ~axis_type:Weak (Int 16) [ 0 ] in
  let store =
    Ops.store (Ops.index out [ r ]) (Ops.float ~dtype:Float32 value)
  in
  Ops.sink ~kernel:(Ops.kernel_info ?opts_to_apply ()) [ Ops.end_ store [ r ] ]

(* A compiler that counts its compilations. *)
let counting () =
  let compiled = Atomic.make 0 in
  let compiler =
    Renderer.Compiler.v (fun src ->
        Atomic.incr compiled;
        src)
  in
  (compiled, renderer_for ~compiler sm_89_target)

(* A table of binaries that no other test or run names: after a directory made
   for this test alone. *)
let fresh_table () =
  "test_codegen_" ^ Digest.to_hex (Digest.string (temp_dir ()))

let keeps_its_programs () =
  let compiled, r = counting () in
  let k = fresh_kernel () in
  let p = Codegen.to_program k r in
  let again = Codegen.to_program (Graph.of_string (Graph.to_string k)) r in
  same_graph p again;
  equal int ~msg:"compilations" 1 (Atomic.get compiled)

(* Two renderers of one target made apart, as each device of a target makes its
   own: one key, and the program made with one serves the other. *)
let serves_renderers () =
  let compiled = Atomic.make 0 in
  let compiler =
    Renderer.Compiler.v (fun src ->
        Atomic.incr compiled;
        src)
  in
  let r = renderer_for ~compiler sm_89_target in
  let r' = renderer_for ~compiler sm_89_target in
  let k = fresh_kernel () in
  equal string ~msg:"one key" (Codegen.program_key k r)
    (Codegen.program_key k r');
  let p = Codegen.to_program k r in
  same_graph p (Codegen.to_program k r');
  equal int ~msg:"compilations" 1 (Atomic.get compiled)

(* Calls of to_program from two domains at once, over two fresh kernels and a
   renderer whose compiler counts: the model is the kernels made so far, each
   compiled once, whatever the order of the calls. *)
type kernels_made = {
  kernels : Ops.t array;
  ren : Renderer.t;
  made : int Atomic.t;
}

let making = abstract "m"

let makes_each_once =
  [
    command "start"
      (Gen.unit @-> makes making)
      (fun () -> Array.make 2 false)
      (fun () ->
        let made, ren = counting () in
        { kernels = Array.init 2 (fun _ -> fresh_kernel ()); ren; made });
    command "to_program"
      (Gen.int_range 0 1 @-> making ^-> returns unit)
      (fun i made -> made.(i) <- true)
      (fun i m -> ignore (Codegen.to_program m.kernels.(i) m.ren));
    command "compilations"
      (making ^-> returns int)
      (fun made -> Array.fold_left (fun n m -> if m then n + 1 else n) 0 made)
      (fun m -> Atomic.get m.made);
  ]

(* to_programs over [n] fresh kernels with [parallel] domains, by a compiler of
   several sources at once that records how many each call compiles. *)
let made_together ~parallel n =
  let calls = ref [] and lock = Mutex.create () in
  let compiler =
    Renderer.Compiler.batch (fun srcs ->
        Mutex.protect lock (fun () -> calls := List.length srcs :: !calls);
        srcs)
  in
  let r = renderer_for ~compiler sm_89_target in
  let ks = List.init n (fun _ -> fresh_kernel ()) in
  Setting.context
    [ B (Setting.parallel, parallel) ]
    (fun () -> Codegen.to_programs (List.map (fun k -> (k, r)) ks));
  (ks, r, !calls)

let compiles_together () =
  let ks, r, calls = made_together ~parallel:3 7 in
  equal int ~msg:"sources compiled" 7 (List.fold_left ( + ) 0 calls);
  less int ~msg:"calls" ~than:4 (List.length calls);
  List.iter
    (fun k ->
      match Codegen.read k r with
      | Some made -> same_graph (Codegen.to_program k r) made
      | None -> fail "a kernel has no program")
    ks

let compiles_in_one_call () =
  let _, _, calls = made_together ~parallel:1 5 in
  equal (list int) [ 5 ] calls

(* Two kernels that differ in their names alone, which have two keys and one
   compiled text, for a renderer whose compiler is [compile], and the call of
   to_programs that makes them on two domains. Each render waits until both
   kernels are being rendered, so that each of two workers takes one: it holds
   the renders, not the compiles that follow them. Where to_programs renders
   both on one domain, the wait does not end, and the test's time limit names
   it. *)
let one_text_twice compile =
  let compiler = Renderer.Compiler.batch compile in
  let base = renderer_for ~compiler sm_89_target in
  let started = Atomic.make 0 and domains = ref [] and lock = Mutex.create () in
  let render uops =
    Atomic.incr started;
    Mutex.protect lock (fun () ->
        domains := (Domain.self () :> int) :: !domains);
    while Atomic.get started < 2 do
      Domain.cpu_relax ()
    done;
    base.render uops
  in
  let r = Kernel_opts.rebuilt ~render base in
  let value = Float.of_int (Atomic.fetch_and_add fresh 1) in
  let named name =
    let out = Shape.param ~shape:[ Int 16 ] 0 Float32 in
    let i = Ops.range ~axis_type:Weak (Int 16) [ 0 ] in
    let store =
      Ops.store (Ops.index out [ i ]) (Ops.float ~dtype:Float32 value)
    in
    Ops.sink ~kernel:(Ops.kernel_info ~name ()) [ Ops.end_ store [ i ] ]
  in
  let a = named "a" and b = named "b" in
  not_equal string ~msg:"keys" (Codegen.program_key a r)
    (Codegen.program_key b r);
  let make () =
    let made =
      match
        Setting.context
          [ B (Setting.parallel, 2) ]
          (fun () -> Codegen.to_programs [ (a, r); (b, r) ])
      with
      | () -> Ok ()
      | exception e -> Error e
    in
    equal int ~msg:"domains that rendered" 2
      (List.length (List.sort_uniq Int.compare !domains));
    match made with Ok () -> () | Error e -> raise e
  in
  (r, a, b, make)

let compiles_shared_text_once () =
  let compiled = ref [] and lock = Mutex.create () in
  let r, a, b, make =
    one_text_twice (fun srcs ->
        Mutex.protect lock (fun () -> compiled := srcs @ !compiled);
        srcs)
  in
  make ();
  equal int ~msg:"sources compiled" 1 (List.length !compiled);
  let made name k =
    match Codegen.read k r with
    | Some p ->
        equal string ~msg:(name ^ "'s binary") (List.hd !compiled)
          (Uops.binary_of p);
        p
    | None -> fail (name ^ " has no program")
  in
  not_equal string ~msg:"the programs' sources"
    (source (made "a" a))
    (source (made "b" b))

(* A rejected text: the worker that waits for the other's compile finds no
   binary and compiles the text itself, which raises. *)
let shared_text_raises () =
  let calls = Atomic.make 0 in
  let _, _, _, make =
    one_text_twice (fun _ ->
        Atomic.incr calls;
        raise (Renderer.Compiler.Compile_error "rejected"))
  in
  raises (Renderer.Compiler.Compile_error "rejected") make;
  equal int ~msg:"compiles" 2 (Atomic.get calls)

(* Workers' compiles of six kernels, the fourth's source rejected until the test
   accepts it: the first call raises, and the next makes every program the first
   did not keep. *)
let remakes_after_raise () =
  let ks = List.init 6 (fun _ -> fresh_kernel ()) in
  (* What the compiler is given for the fourth: its text compiled, which the
     uncompiling renderer's binary is. *)
  let rejected =
    let k = List.nth ks 3 in
    Uops.binary_of (Codegen.compile (Codegen.linearize k sm_89) sm_89)
  in
  let holds = String.includes ~affix:rejected in
  let refuse = Atomic.make true in
  let compiler =
    Renderer.Compiler.v (fun src ->
        if Atomic.get refuse && holds src then
          raise (Renderer.Compiler.Compile_error "rejected");
        src)
  in
  let r = renderer_for ~compiler sm_89_target in
  let make () =
    Setting.context
      [ B (Setting.parallel, 3) ]
      (fun () -> Codegen.to_programs (List.map (fun k -> (k, r)) ks))
  in
  raises ~msg:"first call" (Renderer.Compiler.Compile_error "rejected") make;
  Atomic.set refuse false;
  make ();
  List.iteri
    (fun i k ->
      match Codegen.read k r with
      | Some made ->
          same_graph
            ~msg:(Printf.sprintf "kernel %d" i)
            (Codegen.to_program k r) made
      | None -> fail (Printf.sprintf "kernel %d has no program" i))
    ks

(* A compiler that rejects its first source: the call that raises keeps nothing,
   and the next makes the program. *)
let raising_keeps_nothing () =
  let compiled = Atomic.make 0 in
  let compiler =
    Renderer.Compiler.v (fun src ->
        if Atomic.fetch_and_add compiled 1 = 0 then
          raise (Renderer.Compiler.Compile_error "first");
        src)
  in
  let r = renderer_for ~compiler sm_89_target in
  let k = fresh_kernel () in
  raises ~msg:"first call" (Renderer.Compiler.Compile_error "first") (fun () ->
      ignore (Codegen.to_program k r));
  is_none ~msg:"after the raise" (Codegen.read k r);
  let p = Codegen.to_program k r in
  equal int ~msg:"compilations" 2 (Atomic.get compiled);
  match Codegen.read k r with
  | Some q -> same_graph p q
  | None -> fail "the made program is not returned"

(* A kernel a domain is making, its compile held until to_programs on this
   domain has compiled the kernel again: the compiler tags each binary with its
   call's number. *)
let keeps_the_first_made () =
  let calls = Atomic.make 0 and again = Atomic.make false in
  let compiler =
    Renderer.Compiler.v (fun src ->
        let call = Atomic.fetch_and_add calls 1 + 1 in
        if call = 1 then
          while not (Atomic.get again) do
            Domain.cpu_relax ()
          done
        else Atomic.set again true;
        string_of_int call ^ src)
  in
  let r = renderer_for ~compiler sm_89_target and k = fresh_kernel () in
  let making = Domain.spawn (fun () -> Codegen.to_program k r) in
  while Atomic.get calls = 0 do
    Domain.cpu_relax ()
  done;
  Setting.context
    [ B (Setting.parallel, 1) ]
    (fun () -> Codegen.to_programs [ (k, r) ]);
  let first = Domain.join making in
  equal int ~msg:"compilations" 2 (Atomic.get calls);
  equal char ~msg:"the call that made the first" '1' (Uops.binary_of first).[0];
  equal string ~msg:"the binary kept" (Uops.binary_of first)
    (Uops.binary_of (require_some (Codegen.read k r)))

(* Kernels whose programs are kept: to_programs finds them all on the calling
   domain. *)
let spawns_no_domain () =
  let ks = List.init 3 (fun _ -> fresh_kernel ()) in
  List.iter (fun k -> ignore (Codegen.to_program k sm_89)) ks;
  let before = Worker.spawns () in
  Setting.context
    [ B (Setting.parallel, 4) ]
    (fun () -> Codegen.to_programs (List.map (fun k -> (k, sm_89)) ks));
  equal int ~msg:"domains spawned" before (Worker.spawns ())

(* Three kernels asking for beams of widths 1, 2 and 3, made with a beam search
   that records the widths it is asked for. *)
let beams_in_order () =
  let asked, beam = recording () in
  let ks = List.map (fun w -> asking ~beam:w (fresh_kernel ())) [ 1; 2; 3 ] in
  Setting.context
    [ B (Setting.parallel, 4) ]
    (fun () ->
      Codegen.to_programs ~beam
        ~samples:
          (List.map (fun k -> (Codegen.program_key k sm_89, no_scalars)) ks)
        (List.map (fun k -> (k, sm_89)) ks));
  equal (list int) [ 1; 2; 3 ] (List.rev !asked)

(* Every setting a program depends on keeps a program made under another value
   from being returned: the program is made, and compiled, again. Among them, a
   setting its caller declares to reach output, of which codegen knows
   nothing. *)
let declared = Setting.int ~reach:Output "TOLK_TEST_CODEGEN" 0

let separates setting () =
  let compiled, r = counting () in
  let k = fresh_kernel () in
  ignore (Codegen.to_program k r);
  ignore (Setting.context [ setting ] (fun () -> Codegen.to_program k r));
  equal int ~msg:"compilations" 2 (Atomic.get compiled)

(* Kernels that read a buffer at [r0 + r1], at [r1 + r0], or at [r0 + 2 r1] that
   one does not, and add a fresh constant. Two kernels share a key only where
   they render one source: the two orders of the commutative sum share both, and
   one program, made once; the other index differs in both. *)
let serves_commuted_index () =
  let compiled, r = counting () in
  let value = Float.of_int (Atomic.fetch_and_add fresh 1) in
  let kernel index =
    let out = Shape.param ~shape:[ Int 16 ] 0 Float32 in
    let x = Shape.param ~shape:[ Int 16 ] 1 Float32 in
    let r0 = Ops.range ~axis_type:Weak (Int 4) [ 0 ]
    and r1 = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
    let read =
      Ops.add (Ops.index x [ index r0 r1 ]) (Ops.float ~dtype:Float32 value)
    in
    let store = Ops.store (Ops.index out [ Ops.O.((r0 * int 4) + r1) ]) read in
    Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ store [ r0; r1 ] ]
  in
  let k = kernel Ops.add and k' = kernel (fun r0 r1 -> Ops.add r1 r0) in
  let other = kernel (fun r0 r1 -> Ops.O.(r0 + (r1 * int 2))) in
  let _, fresh_r = counting () in
  let rendered k =
    source (Codegen.compile (Codegen.linearize k fresh_r) fresh_r)
  in
  let key k = Codegen.program_key k r in
  equal string ~msg:"one source for both orders" (rendered k) (rendered k');
  equal string ~msg:"one key for both orders" (key k) (key k');
  not_equal string ~msg:"another source for another index" (rendered k)
    (rendered other);
  not_equal string ~msg:"another key for another index" (key k) (key other);
  let p = Codegen.to_program k r and p' = Codegen.to_program k' r in
  equal string ~msg:"the kept program's source" (rendered k') (source p');
  equal string ~msg:"one program" (source p) (source p');
  equal int ~msg:"compilations" 1 (Atomic.get compiled)

let target_of p =
  match Ops.arg p with
  | Program { target; _ } -> target.renderer
  | _ -> invalid_arg "a program holds its target"

let separates_targets () =
  let k = fresh_kernel () in
  equal string "CUDA" (target_of (Codegen.to_program k sm_89));
  equal string "METAL" (target_of (Codegen.to_program k (metal ())))

(* Two compilers that differ only in their options, which each names in its key,
   made and used with CCACHE=0: a program compiled by one is not returned for
   the other. *)
let separates_compilers_without_ccache () =
  let compiled = Atomic.make 0 in
  let compiler options =
    Renderer.Compiler.v
      ~cachekey:(fun () -> "test_codegen_options_" ^ options)
      (fun src ->
        Atomic.incr compiled;
        options ^ src)
  in
  let k = fresh_kernel () in
  Setting.context
    [ B (Setting.ccache, false) ]
    (fun () ->
      List.iter
        (fun options ->
          ignore
            (Codegen.to_program k
               (renderer_for ~compiler:(compiler options) sm_89_target)))
        [ "-O1"; "-O2" ]);
  equal int ~msg:"compilations" 2 (Atomic.get compiled)

(* [read] waits for no program being made: a compiler that starts compiling,
   then holds the compilation, and with it the program's entry, until [read] has
   answered. *)
let read_waits_for_none () =
  let started = Atomic.make false and answered = Atomic.make false in
  let compiler =
    Renderer.Compiler.v (fun src ->
        Atomic.set started true;
        while not (Atomic.get answered) do
          Domain.cpu_relax ()
        done;
        src)
  in
  let r = renderer_for ~compiler sm_89_target and k = fresh_kernel () in
  let making = Domain.spawn (fun () -> Codegen.to_program k r) in
  while not (Atomic.get started) do
    Domain.cpu_relax ()
  done;
  is_none ~msg:"while it is made" (Codegen.read k r);
  Atomic.set answered true;
  let p = Domain.join making in
  match Codegen.read k r with
  | Some q -> same_graph p q
  | None -> fail "the made program is not returned"

(* One binary per source *)

(* [out[i] = 2 inp[i]] over the first [n] floats of buffers of [size], [n] by
   default, named [name], as kernels of one operation over two extents are,
   their names after their shapes. [inp] has [inp_size], [size] by default, and
   the name [input], if given. *)
let doubled ?size ?inp_size ?input ~name n =
  let size = Option.value size ~default:n in
  let inp_size = Option.value inp_size ~default:size in
  let out = Shape.param ~shape:[ Ops.Int size ] 0 Float32
  and inp = Shape.param ~shape:[ Ops.Int inp_size ] ?name:input 1 Float32 in
  let r = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let twice = Ops.O.(Ops.index inp [ r ] * Ops.float ~dtype:Float32 2.) in
  Ops.sink ~kernel:(Ops.kernel_info ~name ())
    [ Ops.end_ (Ops.store (Ops.index out [ r ]) twice) [ r ] ]

(* A kernel's name shows in its source, and is no part of its binary. *)
let renaming_keeps_the_binary () =
  let a = Codegen.to_program (doubled ~name:"twice_a" 64) sm_89
  and b = Codegen.to_program (doubled ~name:"twice_b" 64) sm_89 in
  not_equal string ~msg:"sources, which show their names" (source a) (source b);
  equal string ~msg:"binaries" (Uops.binary_of a) (Uops.binary_of b)

(* On a GPU, the launch sizes show in the source, in comments, and are no part
   of its binary: kernels over two extents of buffers of one size, which the
   optimiser treats alike, take one binary. Rendering needs no GPU. *)
let gpu_extents_keep_the_binary () =
  let at n =
    Codegen.to_program
      (doubled ~size:8192 ~name:(Printf.sprintf "twice_%d" n) n)
      sm_89
  in
  let small = at 4096 and large = at 8192 in
  not_equal string ~msg:"sources, which show their launch sizes" (source small)
    (source large);
  equal string ~msg:"binaries" (Uops.binary_of small) (Uops.binary_of large)

(* On a GPU, a parameter's name shows its buffer's size, and is no part of the
   binary: kernels over buffers of two sizes, or whose parameters are named
   apart, compile once. *)
let gpu_buffer_sizes_compile_once () =
  let compiled = Atomic.make 0 in
  let table = fresh_table () in
  let compiler =
    Renderer.Compiler.v
      ~cachekey:(fun () -> table)
      (fun src ->
        Atomic.incr compiled;
        src)
  in
  let cuda = renderer_for ~compiler sm_89_target in
  let over ?input size =
    Codegen.to_program (doubled ~size ?input ~name:"twice" 64) cuda
  in
  let small = over 4096 and large = over 8192 in
  not_equal string ~msg:"sources, which show their buffers' sizes"
    (source small) (source large);
  ignore (over ~input:"x" 8192);
  equal int ~msg:"compilations" 1 (Atomic.get compiled)

(* The identifiers of [text] in order, outside its comments, which the renderers
   write as [/* */]. *)
let identifiers text =
  let n = String.length text in
  let word c =
    match c with
    | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' -> true
    | _ -> false
  in
  let at i s = i + 1 < n && text.[i] = s.[0] && text.[i + 1] = s.[1] in
  let rec past_word i =
    if i < n && word text.[i] then past_word (i + 1) else i
  in
  let rec past_comment i =
    if i >= n || at i "*/" then i + 2 else past_comment (i + 1)
  in
  let rec from i acc =
    if i >= n then List.rev acc
    else if at i "/*" then from (past_comment (i + 2)) acc
    else if word text.[i] then
      let j = past_word i in
      let w = String.sub text i (j - i) in
      from j (match w.[0] with '0' .. '9' -> acc | _ -> w :: acc)
    else from (i + 1) acc
  in
  from 0 []

(* The text a GPU kernel compiles renames its source's identifiers one to one,
   so it means what the source means, even where the kernel's name is one a
   parameter takes there. *)
let gpu_renaming =
  [
    ("buffers of 4096 floats", doubled ~size:4096 ~name:"twice" 64);
    ( "an input named data0",
      doubled ~size:4 ~inp_size:8 ~input:"data0" ~name:"twice" 4 );
    ("a kernel named tolk_arg1", doubled ~name:"tolk_arg1" 64);
  ]

let renames_one_to_one (_, kernel) =
  let prg = Codegen.to_program kernel sm_89 in
  let shown = identifiers (source prg)
  and compiled = identifiers (Uops.binary_of prg) in
  equal int ~msg:"identifiers" (List.length shown) (List.length compiled);
  let forth = Hashtbl.create 64 and back = Hashtbl.create 64 in
  let agree tbl a b =
    match Hashtbl.find_opt tbl a with
    | Some b' -> equal string ~msg:("the renaming of " ^ a) b' b
    | None -> Hashtbl.add tbl a b
  in
  List.iter2
    (fun a b ->
      agree forth a b;
      agree back b a)
    shown compiled

(* Kernels over two extents on the host compile to one binary, which runs each
   over its own extent: the launch passes it. *)
let host_extents_share_a_binary () =
  let host = Lazy.force host in
  let at n =
    Codegen.to_program (doubled ~name:(Printf.sprintf "twice_%d" n) n) host
  in
  let small = at 4096 and large = at 12288 in
  equal string ~msg:"binaries" (Uops.binary_of small) (Uops.binary_of large);
  List.iter
    (fun (n, prg) ->
      let inp = Array.init n (fun i -> `Float (Float.of_int (i - 100))) in
      let twice =
        Array.map (function `Float f -> `Float (2. *. f) | v -> v) inp
      in
      equal (array Dtypes.value)
        ~msg:(Printf.sprintf "%d elements" n)
        twice
        (List.assoc 0 (Run.on_host prg [ (1, inp) ])))
    [ (4096, small); (12288, large) ]

(* Two kernels of one source compile once while the compiler's binaries are
   kept: the second finds the first's. *)
let compiles_once_per_source () =
  let compiled = Atomic.make 0 in
  let table = fresh_table () in
  let compiler =
    Renderer.Compiler.v
      ~cachekey:(fun () -> table)
      (fun src ->
        Atomic.incr compiled;
        src)
  in
  let r = renderer_for ~compiler sm_89_target in
  List.iter
    (fun name -> ignore (Codegen.to_program (doubled ~name 64) r))
    [ "once_a"; "once_b" ];
  equal int ~msg:"compilations" 1 (Atomic.get compiled)

(* A kernel of code in the target's language, [code], on [out], named [name]. *)
let coded ?(name = "coded") code =
  let out = Shape.param ~shape:[ Ops.Int 2 ] 0 Float32 in
  Ops.sink ~kernel:(Ops.kernel_info ~name ())
    [ Ops.call (Ops.native (Ops.Format code)) [ Ops.index out [ Ops.int 0 ] ] ]

let compiled code = Uops.binary_of (Codegen.to_program (coded code) sm_89)

(* The text compiled means what the source means: kernels whose code differs
   after what a reader could take for a comment's opener or closer keep two
   binaries, where a reader that took it for one would drop the code between.
   Each row is code whose [HOLE] the two kernels fill apart. Line splices (a
   backslash, blanks and a newline) and trigraphs ([??/], a backslash before
   C++17) join or end comments before C reads them. *)
let apart =
  [
    ( "a line comment holding a block comment's opener",
      "// /*\n{0}[0] = HOLE; /* */" );
    ( "a string holding a block comment's opener",
      "(void)\"/*\"; {0}[0] = HOLE; /* */" );
    ("a raw string holding a quote", "(void)R\"x(\"/*)x\"; {0}[0] = HOLE; /* */");
    ("a splice opening a line comment", "/\\\n/ see /*\n{0}[0] = HOLE;\n/* 4 */");
    ("a splice closing a block comment", "/* a *\\\n/ {0}[0] = HOLE; /* b */");
    ( "a backslash, a blank and a newline after a line comment",
      "// a \\ \n/*\n{0}[0] = HOLE;\n/* 4 */" );
    ("a backslash continuing a line comment", "// a \\\n{0}[0] = HOLE; /* */");
    ("a trigraph in a string", "{0}[0] = sizeof(\"??/\" /* HOLE */ \");");
  ]

(* [template] with each [HOLE] written [v]. *)
let filled template v =
  let rec from i =
    match String.index_from_opt template i 'H' with
    | Some j
      when j + 4 <= String.length template && String.sub template j 4 = "HOLE"
      ->
        String.sub template i (j - i) ^ v ^ from (j + 4)
    | Some j -> String.sub template i (j + 1 - i) ^ from (j + 1)
    | None -> String.sub template i (String.length template - i)
  in
  from 0

let keeps_apart (_, template) =
  not_equal string ~msg:"binaries"
    (compiled (filled template "1.0f"))
    (compiled (filled template "22.0f"))

(* A comment after a C++ digit separator is a comment, which no binary holds. *)
let reads_digit_separators () =
  equal string ~msg:"binaries"
    (compiled "{0}[0] = 1'000; /* one */")
    (compiled "{0}[0] = 1'000; /* two */")

let sharing =
  group "kernels of one source take one binary"
    [
      test "a kernel's name is no part of its binary" renaming_keeps_the_binary;
      test "a GPU kernel's launch sizes are no part of its binary"
        gpu_extents_keep_the_binary;
      test "GPU kernels over buffers of two sizes compile once"
        gpu_buffer_sizes_compile_once;
      cases "a GPU kernel's compiled text renames its identifiers one to one"
        ~id:fst gpu_renaming renames_one_to_one;
      test "host kernels over two extents run one binary"
        host_extents_share_a_binary;
      test "kernels of one source compile once" compiles_once_per_source;
      cases "kernels of two sources keep two binaries" ~id:fst apart keeps_apart;
      test "a comment after a digit separator is no part of a binary"
        reads_digit_separators;
    ]

let caching =
  group "programs are kept"
    [
      test "read is no program before to_program, then its program" (fun () ->
          let compiled, r = counting () in
          let k = fresh_kernel () in
          is_none ~msg:"before" (Codegen.read k r);
          equal int ~msg:"compilations before" 0 (Atomic.get compiled);
          let p = Codegen.to_program k r in
          match Codegen.read k r with
          | Some q ->
              same_graph p q;
              equal int ~msg:"compilations" 1 (Atomic.get compiled)
          | None -> fail "the made program is not returned");
      test "read waits for no program being made" read_waits_for_none;
      test "a second call with an equal kernel compiles nothing"
        keeps_its_programs;
      stateful ~count:16 ~steps:6 ~domains:2
        "calls from two domains at once make each program once, compiled once"
        makes_each_once;
      test "a call that raises keeps nothing, and the next makes the program"
        raising_keeps_nothing;
      test
        "to_programs makes each kernel's program, compiled in at most a list \
         per domain"
        compiles_together;
      test "to_programs on one domain compiles every source in one call"
        compiles_in_one_call;
      test "to_programs compiles once a text two domains render"
        compiles_shared_text_once;
      test "to_programs raises for a text two domains render that is rejected"
        shared_text_raises;
      test "to_programs after a call that raised makes the rest"
        remakes_after_raise;
      test "to_programs over kernels whose programs are kept spawns no domain"
        spawns_no_domain;
      test
        "to_programs makes again a kernel to_program is making on another \
         domain, and keeps to_program's"
        keeps_the_first_made;
      test
        "to_programs makes kernels that ask for a beam search in turn, in order"
        beams_in_order;
      test "read raises Invalid_argument on a node that is no kernel" (fun () ->
          rejects (fun () -> Codegen.read (Ops.int 1) sm_89));
      group "a program is made again under another value of"
        (List.map
           (fun (name, setting) -> test name (separates setting))
           Setting.
             [
               ("NOOPT", B (noopt, true));
               ("BEAM", B (beam, 1));
               ("JITBEAM", B (jitbeam, Some 1));
               ("ALLOW_TF32", B (allow_tf32, true));
               ("TUPLE_ORDER", B (tuple_order, false));
               ("a setting its caller declares", B (declared, 1));
             ]);
      test
        "a program is not returned for a compiler of other options, with \
         CCACHE=0"
        separates_compilers_without_ccache;
      test "a program for one target is not returned for another"
        separates_targets;
      test "two renderers of one target make one program" serves_renderers;
      test
        "kernels share a key where they render one source, as a sum of ranges \
         in either order does"
        serves_commuted_index;
    ]

(* Linearizing *)

(* Drawn from every recorded kernel that compiles, with one that packs its
   arguments, a split host kernel and one on tensor cores as examples. *)
let completes_linearize =
  let rows = List.filter compiles rows in
  prop ~count:20
    ~examples:
      (List.map row_named [ "add_metal"; "conv_clang"; "matmul_tc_cuda" ])
    "compile completes linearize into the program to_program makes"
    Gen.(
      with_pp
        (fun ppf row -> Format.pp_print_string ppf (row "name"))
        (of_list rows))
    (fun row ->
      under row (fun () ->
          let k = kernel row and ren = renderer_of_row row in
          let lin = Codegen.linearize k ren in
          let prg = Codegen.to_program k ren in
          cover "packed arguments" ren.packed_args;
          cover "a split host kernel"
            (Option.is_some (kernel_info (Ops.nth prg 0)).split);
          cover "tensor cores"
            (List.exists
               (fun u -> Op.equal (Ops.op u) Wmma)
               (Ops.src (Ops.nth prg 1)));
          same_graph ~msg:"its first two" (first 2 prg) lin;
          same_graph prg (Codegen.compile lin ren)))

(* A kernel optimised by hand, as a search optimises its candidates: the
   scheduler of its prepared kernel with [upcast4] applied. *)
let optimised_by_hand k ren =
  let s = Postrange.Scheduler.v (Codegen.prepared k) ren in
  Postrange.Scheduler.convert_weak_to_global s;
  ignore (Result.get_ok (Postrange.Scheduler.apply_opt s upcast4));
  Postrange.Scheduler.get_optimized_ast s

let linearizes_as_listed () =
  let k = fresh_kernel () in
  same_graph
    (first 2
       (Codegen.to_program (asking ~opts_to_apply:[ upcast4 ] ~beam:0 k) sm_89))
    (Codegen.linearize ~optimize:true (optimised_by_hand k sm_89) sm_89)

(* Under ASSERT_COMPILE, compile still compiles, and its binary is not kept in
   its compiler's table. The compiler returns the text it compiles, so the
   binary is that text, the key [kept] looks up; the binary compile_cached then
   keeps, [kept] finds. *)
let compile_keeps_no_binary () =
  let compiled = Atomic.make 0 in
  let table = fresh_table () in
  let compiler =
    Renderer.Compiler.v
      ~cachekey:(fun () -> table)
      (fun src ->
        Atomic.incr compiled;
        src)
  in
  let r = renderer_for ~compiler sm_89_target in
  let lin = Codegen.linearize (fresh_kernel ()) r in
  let p =
    Setting.context
      [ B (Setting.assert_compile, true) ]
      (fun () -> Codegen.compile lin r)
  in
  let text = Uops.binary_of p in
  equal int ~msg:"compilations" 1 (Atomic.get compiled);
  is_none ~msg:"the binary kept" (Renderer.Compiler.kept compiler text);
  ignore (Renderer.Compiler.compile_cached compiler text);
  is_some ~msg:"the binary compile_cached keeps"
    (Renderer.Compiler.kept compiler text)

let linearizing =
  group "linearize and compile"
    [
      completes_linearize;
      test "linearize compiles nothing" (fun () ->
          let compiled, r = counting () in
          ignore (Codegen.linearize (fresh_kernel ()) r);
          equal int 0 (Atomic.get compiled));
      test "compile keeps nothing: each call compiles" (fun () ->
          let compiled, r = counting () in
          let lin = Codegen.linearize (fresh_kernel ()) r in
          ignore (Codegen.compile lin r);
          ignore (Codegen.compile lin r);
          equal int 2 (Atomic.get compiled));
      test "compile refuses what linearize does not make" (fun () ->
          let k = fresh_kernel () in
          rejects (fun () -> Codegen.compile k sm_89);
          rejects (fun () -> Codegen.compile (Codegen.to_program k sm_89) sm_89));
      test "to_program refuses a program" (fun () ->
          let lin = Codegen.linearize (fresh_kernel ()) sm_89 in
          rejects (fun () -> Codegen.to_program lin sm_89));
      test
        "linearize of a kernel optimised by hand is the program of the kernel \
         that lists its optimisations"
        linearizes_as_listed;
      test "compile under ASSERT_COMPILE compiles and keeps no binary"
        compile_keeps_no_binary;
    ]

(* Instructions

   A toy instruction set, whose one instruction is the store [st]. Its matchers
   report each node they see. Its listing is its instructions' names on a line,
   and its machine code the same names, one a line. *)

type seen = Selected of Op.t | Assembled

let pp_seen ppf = function
  | Selected o -> Format.fprintf ppf "Selected %a" Op.pp o
  | Assembled -> Format.fprintf ppf "Assembled"

let codes uops =
  List.filter_map
    (fun u ->
      match (Ops.op u, Ops.src u) with
      | Op.Call, code :: _ -> (
          match Ops.arg code with
          | Ops.Native { code = Instruction name; _ } -> Some name
          | _ -> None)
      | _ -> None)
    uops

let listing uops = String.concat ", " (codes uops)

let stores_only see =
  let any = Ops.Upat.v ~op:Op.Set.all ~name:"u" () in
  let rules f =
    Ops.Pattern_matcher.v (fun () -> [ Ops.Pattern_matcher.rule_ctx any f ])
  in
  let select () m =
    let u = m "u" in
    see (Selected (Ops.op u));
    match (Ops.op u, Ops.src u) with
    | Op.Store, at :: v -> Some (Ops.ins ~dtype:Void at "st" v)
    | _ -> None
  in
  let asm prg lin =
    see Assembled;
    same_graph ~msg:"the instructions" (Ops.nth prg 1) lin;
    String.concat "\n" (codes (Ops.src lin))
  in
  let nothing = Ops.Pattern_matcher.fold (fun () -> []) in
  {
    Isa.selection =
      Fun.const
        { Isa.isel_matcher = rules select; jump = (fun ~holds:_ c _ -> c) };
    meeting = None;
    reads_lanes = false;
    any_length = false;
    pre_regalloc_matcher = nothing;
    files = Fun.const [];
    guards = false;
    choices = (fun _ -> []);
    writes = (fun _ -> Over_any);
    assign_spill_slot = (fun _ _ -> 0);
    spill = (fun _ r -> r);
    fill = (fun _ r -> r);
    from_memory = (fun _ _ _ -> None);
    insert_linearized = (fun _ lines -> lines);
    post_regalloc_matcher = nothing;
    pace = None;
    joins = (fun _ ~threads:_ -> true);
    asm;
  }

(* A renderer of the toy's target, which takes a kernel's arguments packed. Its
   programs are kept under its [name]. *)
let toy_renderer name output =
  Renderer.v ~name ~operations:sm_89.operations ~render:listing
    ~packed_args:true ~output ~has_local:false ~global_max:[]
    (target "CPU" "TOY" "toy")

let instructing ?(see = ignore) name =
  toy_renderer name (Instructions (stores_only see))

(* [O[0] = R[0]], [R] a register of slot -3 set to [A[0]]. *)
let through_register () =
  let o = Shape.param ~shape:[ Int 1 ] 0 Int32
  and a = Shape.param ~shape:[ Int 1 ] 1 Int32 in
  let r = Shape.placeholder ~slot:(-3) ~addrspace:Reg [ 1 ] Int32 in
  let first u = Ops.index u [ Ops.int 0 ] in
  let r = Ops.after r [ Ops.store (first r) (first a) ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
    [ Ops.store (first o) (first r) ]

let selects_then_assembles () =
  let seen = ref [] in
  let see e = seen := e :: !seen in
  let toy = instructing ~see (fresh_table ()) in
  let prg = Codegen.to_program (through_register ()) toy in
  let seen = List.rev !seen in
  let step = Testable.make ~pp:pp_seen ~equal:( = ) in
  equal step ~msg:"the sink selected first" (Selected Sink) (List.hd seen);
  equal (list step) ~msg:"assembled once, last" [ Assembled ]
    (List.filteri (fun i s -> s = Assembled || i = List.length seen - 1) seen);
  prg

let in_four_sources () =
  let prg = selects_then_assembles () in
  let op = Testable.make ~pp:Op.pp ~equal:Op.equal in
  equal (list op) ~msg:"its sources"
    [ Sink; Linear; Source; Binary ]
    (List.map Ops.op (Ops.src prg));
  let lin = Ops.nth prg 1 in
  equal (list string) ~msg:"its instructions" [ "st"; "st" ]
    (codes (Ops.src lin));
  equal string ~msg:"its listing" "st, st" (source prg);
  equal string ~msg:"its machine code" "st\nst" (Uops.binary_of prg)

(* A list of instructions is readied line by line, given registers, given its
   frame, then rewritten line by line, each step seeing the last one's lines:
   each adds an instruction to the stores. *)
let allocates_in_order () =
  let first = ref true and steps = ref [] in
  let mark name = Ops.ins ~dtype:Void (Ops.int 0) name [] in
  let step name lines = steps := (name, codes lines) :: !steps in
  let isa = stores_only ignore in
  let readied (ctx : Isa.linear_ctx) m =
    if not !first then None
    else begin
      first := false;
      ctx.stack_size <- 8;
      Some (m "u", [ mark "ready"; m "u" ])
    end
  in
  let framed (ctx : Isa.linear_ctx) lines =
    equal int ~msg:"one context" 8 ctx.stack_size;
    step "frame" lines;
    mark "enter" :: lines
  in
  let finished _ m =
    if codes [ m "u" ] <> [ "enter" ] then None
    else Some (m "u", [ m "u"; mark "finished" ])
  in
  let lines f =
    let any = Ops.Upat.v ~op:Op.Set.all ~name:"u" () in
    Ops.Pattern_matcher.(fold (fun () -> [ rule_ctx any f ]))
  in
  let isa =
    {
      isa with
      pre_regalloc_matcher = lines readied;
      insert_linearized = framed;
      post_regalloc_matcher = lines finished;
    }
  in
  let prg =
    Codegen.linearize (through_register ())
      (toy_renderer (fresh_table ()) (Instructions isa))
  in
  equal
    (list (pair string (list string)))
    ~msg:"the lines given a frame"
    [ ("frame", [ "ready"; "st"; "st" ]) ]
    !steps;
  equal (list string) ~msg:"the program's instructions"
    [ "enter"; "finished"; "ready"; "st"; "st" ]
    (codes (Ops.src (Ops.nth prg 1)))

(* Selection sees the one parameter that holds the kernel's packed arguments,
   and the program's estimates are its kernel's before selection. *)
let selects_packed () =
  let params = ref 0 in
  let see = function Selected Param -> incr params | _ -> () in
  let linearized ren = Codegen.linearize (through_register ()) ren in
  let selected = linearized (instructing ~see "Toy") in
  equal int ~msg:"parameters selected" 1 !params;
  equal string ~msg:"estimates"
    (estimates_of (linearized (toy_renderer "Toy" (Source uncompiled))))
    (estimates_of selected)

(* [O[0] = A[0]] and [A[0] = 1], in no order. *)
let unordered =
  let o = Shape.param ~shape:[ Int 1 ] 0 Int32
  and a = Shape.param ~shape:[ Int 1 ] 1 Int32 in
  let first u = Ops.index u [ Ops.int 0 ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"unordered" ~opts_to_apply:[] ())
    [
      Ops.store (first o) (first a);
      Ops.store (first a) (Ops.int ~dtype:Int32 1);
    ]

(* [B[i] = A[i]] and [A[j] = 1], a loop each, in no order: the sink's sources
   decide which loop would be chained first. *)
let unordered_loops flip =
  let param = Shape.param ~shape:[ Int 4 ] in
  let b = param 0 Int32 and a = param 1 Int32 in
  let loop id store =
    let i = Ops.range (Int 4) [ id ] in
    Ops.end_ (store (fun u -> Ops.index u [ i ])) [ i ]
  in
  let copy = loop 0 (fun at -> Ops.store (at b) (at a))
  and fill = loop 1 (fun at -> Ops.store (at a) (Ops.int ~dtype:Int32 1)) in
  Ops.replace unordered ~src:(if flip then [ fill; copy ] else [ copy; fill ])

let reads_before_stores name ren =
  let reads (_, k, n) =
    let ints f = Array.init n (fun i -> `Int (Bigint.of_int (f i))) in
    let old = ints (fun i -> 7 + i) in
    let out = Run.on_host (Codegen.to_program k (ren ())) [ (1, old) ] in
    let values = array Dtypes.value in
    equal ~msg:"read" values old (List.assoc 0 out);
    equal ~msg:"stored" values (ints (fun _ -> 1)) (List.assoc 1 out)
  in
  cases name
    ~id:(fun (name, _, _) -> name)
    [
      ("beside the store", unordered, 1);
      ("in a loop listed first", unordered_loops false, 4);
      ("in a loop listed last", unordered_loops true, 4);
    ]
    reads

(* Kernels in instructions among kernels that are compiled. *)
let assembles_among_compiled () =
  let assembled = Atomic.make 0 in
  let see = function Assembled -> Atomic.incr assembled | _ -> () in
  let toy = instructing ~see (fresh_table ()) in
  let ks = List.init 6 (fun _ -> fresh_kernel ()) in
  let rens =
    List.mapi (fun i k -> (k, if i mod 2 = 0 then toy else sm_89)) ks
  in
  Setting.context
    [ B (Setting.parallel, 3) ]
    (fun () -> Codegen.to_programs rens);
  equal int ~msg:"kernels assembled" 3 (Atomic.get assembled);
  List.iter
    (fun (k, ren) -> is_some ~msg:"each is kept" (Codegen.read k ren))
    rens

(* The programs that a host's launch of two kernels calls. The first two renders
   wait for each other, so each is on a domain of its own, and the launch's
   comes after them. Where one domain makes both, the wait does not end, and the
   test's time limit names it. *)
let members_made_together () =
  let base = Run.instructions () in
  let started = Atomic.make 0 in
  let render uops =
    Atomic.incr started;
    while Atomic.get started < 2 do
      Domain.cpu_relax ()
    done;
    base.render uops
  in
  let ren = Kernel_opts.rebuilt ~render base in
  let call k = Ops.call k [ Ops.new_buffer "CPU" 16 Float32 ] in
  let members = List.init 2 (fun _ -> fresh_kernel ()) in
  let launch = Ops.body (Shape.launch (List.map call members)) in
  Setting.context
    [ B (Setting.parallel, 2); B (Setting.cachelevel, 0) ]
    (fun () -> Codegen.to_programs [ (launch, ren) ]);
  equal int ~msg:"programs rendered" 3 (Atomic.get started)

let in_instructions =
  group "instructions"
    [
      test
        "a kernel is readied, selected and assembled into a program of four \
         sources"
        in_four_sources;
      test "selection follows the estimates and the packing of arguments"
        selects_packed;
      test "a list is readied, given registers and a frame, then finished"
        allocates_in_order;
      reads_before_stores
        "a load that no store orders reads what was there before" (fun () ->
          Lazy.force host_clang);
      reads_before_stores
        "a load that no store orders reads what was there before, in \
         instructions"
        Run.instructions;
      test "to_programs assembles kernels among others it compiles"
        assembles_among_compiled;
      test "to_programs makes the programs a host's launch calls together"
        members_made_together;
    ]

(* Programs on disk

   A child makes the program of add_clang's kernel and prints it. With
   ASSERT_COMPILE set, a program it would compile fails it instead, so a child
   that succeeds under ASSERT_COMPILE read its program from the disk. Programs
   are kept on disk only for a compiler that caches its binaries: [kept]'s
   binaries are their sources' bytes, kept in a table of their own. *)

let bytes_in table = Renderer.Compiler.v ~cachekey:(fun () -> table) Fun.id
let kept = renderer_for ~compiler:(bytes_in "test_codegen_bytes") metal_target

let printed ?(kernel = add_kernel) ren () =
  print_string (Graph.to_string (Codegen.to_program (Lazy.force kernel) ren))

(* [text], a program's graph, with its packed arguments' parameter naming a
   device. *)
let args = {|ParamArg(slot=0, dtype=dtypes.u8, name="args")|}

let named_args =
  {|ParamArg(slot=0, dtype=dtypes.u8, name="args", device="CPU")|}

let name_device text =
  match String.split_first ~sep:args text with
  | Some (before, after) -> before ^ named_args ^ after
  | None -> failwith "no packed arguments in the program graph"

(* Replaces the entry of add_clang's program for [kept] with its program naming
   a device, and prints it. *)
let plant () =
  let key = Codegen.program_key (Lazy.force add_kernel) kept in
  match Helpers.Diskcache.get ~table:"to_program" key with
  | None -> failwith "no program is kept"
  | Some text ->
      let named = name_device text in
      Helpers.Diskcache.put ~table:"to_program" key named;
      print_string named

let parts =
  [
    ("program", printed kept);
    ("uncached", fun () -> printed (metal ()) ());
    ( "read",
      fun () ->
        match Codegen.read (Lazy.force add_kernel) kept with
        | Some prg -> print_string (Graph.to_string prg)
        | None -> print_string "none" );
    ( "other compiler",
      printed
        (renderer_for ~compiler:(bytes_in "test_codegen_other") metal_target) );
    ( "beam",
      fun () ->
        let _, beam = recording () in
        let k = asking ~beam:1 (Lazy.force add_kernel) in
        print_string
          (Graph.to_string
             (Codegen.to_program ~beam ~samples:no_scalars k kept)) );
    ("name a device", plant);
    ( "instructions",
      fun () ->
        printed
          ~kernel:(lazy (through_register ()))
          (instructing "test_codegen_toy")
          () );
    ( "instructions read",
      fun () ->
        match
          Codegen.read (through_register ()) (instructing "test_codegen_toy")
        with
        | Some prg -> print_string (Graph.to_string prg)
        | None -> print_string "none" );
  ]

let made ?env ?(part = "program") db = Disk_cache.child ?env ~cachedb:db part

let read_from_disk ?(env = []) ?part db =
  made ~env:(("ASSERT_COMPILE", "1") :: env) ?part db

let compile_refused = Error "tried to compile with ASSERT_COMPILE set"
let outcome = Disk_cache.outcome

let the_program () =
  Ok (Graph.to_string (Codegen.to_program (Lazy.force add_kernel) kept))

let reads_back () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"made" (the_program ()) (made db);
  equal outcome ~msg:"read back" (the_program ()) (read_from_disk db)

(* A program made anew is kept beside the first; the binary of its source may be
   read back. *)
let misses_on env () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"made" (the_program ()) (made db);
  (match made ~env db with
  | Ok _ -> ()
  | Error err -> failf "the child failed: %s" err);
  equal int ~msg:"programs kept" 2
    (List.length (Disk_cache.entries ~table:"to_program" db))

let recovers () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"made" (the_program ()) (made db);
  Disk_cache.damage ~table:"to_program" db Disk_cache.truncated;
  equal outcome ~msg:"made again" (the_program ()) (made db);
  equal outcome ~msg:"then read back" (the_program ()) (read_from_disk db)

(* A program read back takes its binary from its compiler's table: with the
   binaries removed, it is compiled again. *)
let takes_its_binary () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"made" (the_program ()) (made db);
  List.iter Sys.remove (Disk_cache.entries ~table:"test_codegen_bytes" db);
  equal outcome ~msg:"binaries removed" compile_refused (read_from_disk db);
  equal outcome ~msg:"made again" (the_program ()) (made db);
  equal outcome ~msg:"then read back" (the_program ()) (read_from_disk db)

let shows_its_source () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"made" (the_program ()) (made db);
  let prg = Codegen.to_program (Lazy.force add_kernel) kept in
  match read_from_disk ~env:[ ("DEBUG", "4") ] db with
  | Ok out -> contains ~sub:(source prg) out
  | Error err -> failf "the child failed: %s" err

(* A program in instructions is kept up to its listing, and assembled again when
   it is read. *)
let reads_instructions () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"read before" (Ok "none")
    (made ~part:"instructions read" db);
  let prg = made ~part:"instructions" db in
  equal outcome ~msg:"made" prg
    (Ok
       (Graph.to_string
          (Codegen.to_program (through_register ())
             (instructing "test_codegen_toy"))));
  equal outcome ~msg:"read back" prg (made ~part:"instructions read" db)

(* An entry of another build is made anew, and replaced by this build's. *)
let ignores_other_builds () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"made" (the_program ()) (made db);
  let programs () =
    List.map
      (fun e -> In_channel.with_open_bin e In_channel.input_all)
      (Disk_cache.entries ~table:"to_program" db)
  in
  let kept = programs () in
  Disk_cache.damage ~table:"to_program" db Disk_cache.of_another_build;
  equal outcome ~msg:"made again" (the_program ()) (made db);
  equal (list string) ~msg:"replaced" kept (programs ())

(* [read] reads a program another process made with its binary, compiling
   nothing, and is none without either, keeping nothing. *)
let read_reads_back () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"nothing kept" (Ok "none") (read_from_disk ~part:"read" db);
  equal (list string) ~msg:"kept nothing" []
    (Disk_cache.entries ~table:"to_program" db);
  equal outcome ~msg:"made" (the_program ()) (made db);
  equal outcome ~msg:"read back" (the_program ())
    (read_from_disk ~part:"read" db);
  List.iter Sys.remove (Disk_cache.entries ~table:"test_codegen_bytes" db);
  equal outcome ~msg:"binaries removed" (Ok "none")
    (read_from_disk ~part:"read" db);
  equal (list string) ~msg:"compiled no binary" []
    (Disk_cache.entries ~table:"test_codegen_bytes" db)

let keeps_no_uncached () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"made" (the_program ()) (made ~part:"uncached" db);
  equal outcome compile_refused (read_from_disk ~part:"uncached" db)

let other_compiler () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"made" (the_program ()) (made db);
  equal outcome compile_refused (read_from_disk ~part:"other compiler" db)

(* A child keeps the program in place of add_clang's, its packed arguments'
   parameter naming a device: Spec.program accepts the program made and refuses
   this one. A child under SPEC=1 reads it back as it is. *)
let reads_back_unchecked () =
  let db = Disk_cache.fresh () in
  equal outcome ~msg:"made" (the_program ()) (made db);
  let planted =
    match made ~part:"name a device" db with
    | Ok text -> Graph.of_string text
    | Error err -> failf "the child failed: %s" err
  in
  let made = Codegen.to_program (Lazy.force add_kernel) kept in
  Spec.type_verify ~calls:Enter Spec.program (Ops.nth made 0);
  raises_match (Exn.invalid_arg ?sub:None) (fun () ->
      Spec.type_verify ~calls:Enter Spec.program (Ops.nth planted 0));
  match read_from_disk ~env:[ ("SPEC", "1") ] db with
  | Ok out -> contains ~sub:named_args out
  | Error err -> failf "the child failed: %s" err

(* A child makes the program of add_clang's kernel asking for a beam search,
   with a search that upcasts. *)
let keeps_no_searched () =
  let db = Disk_cache.fresh () in
  (match made ~part:"beam" db with
  | Ok _ -> ()
  | Error err -> failf "the child failed: %s" err);
  equal (list string) ~msg:"programs kept" []
    (Disk_cache.entries ~table:"to_program" db)

let races () =
  let db = Disk_cache.fresh () in
  let children =
    List.init 4 (fun _ -> Disk_cache.start ~cachedb:db "program")
  in
  List.iter
    (fun c -> equal outcome (the_program ()) (Disk_cache.finish c))
    children;
  equal outcome ~msg:"read back" (the_program ()) (read_from_disk db)

(* Another value of each setting and variable that shapes what compilation
   makes, as the environment holds it: a flag flipped, a number plus one, and a
   string from this table, which a string declared later must join. *)
let other_values () =
  let strings =
    [
      ("GPU_RENDERERS", "NVIDIA");
      ("HCQ_NUM_SDMA", "2");
      ("JITBEAM", "1");
      ("MACHINE_CODE", "1");
    ]
  in
  List.map
    (fun (name, value) ->
      match (value, int_of_string_opt value, float_of_string_opt value) with
      | "true", _, _ -> (name, "0")
      | "false", _, _ -> (name, "1")
      | _, Some n, _ -> (name, string_of_int (n + 1))
      | _, None, Some x -> (name, string_of_float (x +. 1.))
      | _, None, None -> (
          match List.assoc_opt name strings with
          | Some other -> (name, other)
          | None -> failf "%s holds a string: give it another value" name))
    (Setting.shaping ())

let on_disk =
  group "programs are kept on disk"
    [
      test "a program made by one process is read back by the next" reads_back;
      test "read reads back a program and its binary, and is none without"
        read_reads_back;
      group "a program made under one setting is not read back under another"
        (List.map
           (fun (name, value) -> test name (misses_on [ (name, value) ]))
           (other_values ()));
      test "a program read back shows its source at DEBUG 4" shows_its_source;
      test "a program in instructions is read back by the next process"
        reads_instructions;
      test "a program read back takes its binary from its compiler's table"
        takes_its_binary;
      test "a damaged entry is made anew, and replaced" recovers;
      test "an entry of another build of the library is not read back"
        ignores_other_builds;
      test "a program of a compiler that caches no binaries is not kept"
        keeps_no_uncached;
      test "a program of a kernel that asks for a beam search is not kept"
        keeps_no_searched;
      test "a program read back is not checked against Spec.program again"
        reads_back_unchecked;
      test "a program is not read back for a compiler of another table"
        other_compiler;
      test "processes making one program at once all get it" races;
    ]

(* Programs *)

let on_clang row = row "target" = "clang" && compiles row

let estimates row =
  let p = program row in
  match (kernel_info (Ops.nth p 0)).estimates with
  | Some e -> Format.asprintf "%a" Ops.pp_estimates e
  | None -> "none"

(* A split program's instructions count one block; its estimates count the block
   of the whole loop. *)
let whole_loop p uops (e : Ops.estimates) : Ops.estimates =
  match (kernel_info (Ops.nth p 0)).split with
  | None -> e
  | Some s ->
      let lo = variable_of uops s.lo and hi = variable_of uops s.hi in
      let bounds =
        [
          (lo, Ops.int ~dtype:(Ops.dtype lo) 0);
          (hi, Ops.sint_to_uop ~dtype:(Ops.dtype hi) s.iterations);
        ]
      in
      let fill : Ops.sint -> Ops.sint = function
        | Int _ as i -> i
        | Sym u ->
            Shape.ssimplify
              (Ops.substitute ~calls:Skip ~pass:Fixed_point u bounds)
      in
      { ops = fill e.ops; lds = fill e.lds; mem = fill e.mem }

(* A kernel whose arguments are packed is counted before, while its loads read
   its buffers. *)
let counts_its_instructions row =
  let p = program row in
  let uops =
    if (renderer_of_row row).packed_args then Linearizer.linearize (lowered row)
    else Ops.src (Ops.nth p 1)
  in
  equal string
    (Format.asprintf "%a" Ops.pp_estimates
       (whole_loop p uops
          (Renderer.Estimates.of_uops ~ignore_indexing:true uops)))
    (estimates row)

let lowers_the_same_twice row =
  let k = kernel row in
  same_graph (lower row k) (lower row k)

(* A kernel that stores the sum of ten int variables: on arm64, the ones past
   the eighth argument register go on the stack at 4 bytes each. *)
let ten_scalars () =
  let vars =
    List.init 10 (fun i ->
        Ops.variable ~dtype:Int32 (Printf.sprintf "v%d" i) (`Int Bigint.zero)
          (`Int (Bigint.of_int 100)))
  in
  let out = Shape.param ~shape:[ Int 1 ] 0 Int32 in
  let sum = List.fold_left Ops.add (List.hd vars) (List.tl vars) in
  let k =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"ten" ())
      [ Ops.store (Ops.index out [ Ops.int ~dtype:Int32 0 ]) sum ]
  in
  let p = Codegen.to_program k (Lazy.force host) in
  let value v =
    List.assoc (Ops.expr v) (List.mapi (fun i v -> (Ops.expr v, i + 1)) vars)
  in
  let info = match Ops.arg p with Program info -> info | _ -> assert false in
  let scalars = List.filter (fun u -> Ops.addrspace u = Some Alu) info.params in
  let result = Bigarray.(Array1.create int32 c_layout 1) in
  (* The parameters are the pointer to [out], then each variable, a 32-bit
     integer. *)
  (match Rig.Image.load Rig.host (Uops.binary_of p) with
  | Ok image ->
      let fn = require_some (Rig.Image.resolve image Renderer.symbol) in
      let s =
        Rig.Submission.(
          make Rig.host
            [|
              launch
                ~refs:[| write 0 ~at:0 |]
                fn
                ~params:(8 + (4 * List.length scalars));
            |])
      in
      let params = Bytes.make (8 + (4 * List.length scalars)) '\000' in
      List.iteri
        (fun i v ->
          Bytes.set_int32_le params (8 + (4 * i)) (Int32.of_int (value v)))
        scalars;
      let args =
        {
          Rig.Submission.groups = (1, 1, 1);
          threads = (1, 1, 1);
          shared = 0;
          params;
        }
      in
      ignore
        (Rig.submit s
           ~buffers:[| Rig.Buffer.of_bigarray result |]
           ~args:[| args |]
          : Rig.Point.t)
  | Error why -> fail why);
  equal ~msg:"1 + 2 + ... + 10" int32 55l result.{0}

(* Two variables of one name, with different bounds, in [out[0] = a + b]. *)
let one_name_twice () =
  let out = Shape.param ~shape:[ Int 1 ] 0 Int32 in
  let n hi =
    Ops.variable ~dtype:Int32 "n" (Dtype.Value.of_int 0) (Dtype.Value.of_int hi)
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
    [ Ops.store (Ops.index out [ Ops.int 0 ]) (Ops.add (n 10) (n 20)) ]

(* [out[i] = x1[i] + ... + xn[i]] over 1024 floats: a split program, whose entry
   copies the structure of its n + 1 pointers and its bounds. *)
let sum_of n =
  let x k = Ops.index (Shape.param ~shape:[ Int 1024 ] k Float32) in
  let i = Ops.range ~axis_type:Weak (Int 1024) [ 0 ] in
  let xs = List.init n (fun k -> x (k + 1) [ i ]) in
  let out = Shape.param ~shape:[ Int 1024 ] 0 Float32 in
  let sum = List.fold_left Ops.add (List.hd xs) (List.tl xs) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) sum) [ i ] ]

(* The functions that the object of host program [p] calls and does not define,
   which rig takes from the process. On x86_64 Windows those follow a convention
   other than the object's (rig's host Symbols), so the object must call
   none. *)
let undefined_calls p =
  match Rig_elf.of_string (Uops.binary_of p) with
  | Error why -> fail why
  | Ok o ->
      List.sort_uniq String.compare
        (List.filter_map
           (fun (r : Rig_elf.relocation) ->
             match r.symbol.place with
             | Undefined -> Some r.symbol.name
             | _ -> None)
           o.relocations)

let calls_only_its_own n () =
  let p = Codegen.to_program (sum_of n) (Lazy.force host) in
  is_some ~msg:"the program is split" (kernel_info (Ops.nth p 0)).split;
  equal (list string) [] (undefined_calls p)

(* [renamed name src] is [src] with each [name] written [into],
   [Renderer.symbol] by default, and [uncommented src] with each comment a
   space: [src] holds [name] as an identifier alone, and no literal holds a
   comment's marks. *)
let renamed ?(into = Renderer.symbol) name src =
  let n = String.length name and b = Buffer.create (String.length src) in
  let rec from i =
    if i >= String.length src then ()
    else if i + n <= String.length src && String.sub src i n = name then begin
      Buffer.add_string b into;
      from (i + n)
    end
    else begin
      Buffer.add_char b src.[i];
      from (i + 1)
    end
  in
  from 0;
  Buffer.contents b

let uncommented src =
  let b = Buffer.create (String.length src) in
  let rec from i =
    match String.index_from_opt src i '/' with
    | Some j when j + 1 < String.length src && src.[j + 1] = '*' ->
        Buffer.add_substring b src i (j - i);
        Buffer.add_char b ' ';
        let rec close k =
          if src.[k] = '*' && src.[k + 1] = '/' then k + 2 else close (k + 1)
        in
        from (close (j + 2))
    | Some j ->
        Buffer.add_substring b src i (j + 1 - i);
        from (j + 1)
    | None -> Buffer.add_substring b src i (String.length src - i)
  in
  from 0;
  Buffer.contents b

let scalars_of (p : Ops.program_info) =
  List.filter (fun u -> Ops.addrspace u = Some Alu) p.params

let variable_slots prg =
  match Ops.arg prg with
  | Program p ->
      List.map
        (fun v ->
          match Ops.arg v with
          | Param q -> q.slot
          | _ -> invalid_arg "a variable of a program is a parameter")
        (scalars_of p)
  | _ -> invalid_arg "a program holds its program information"

let programs =
  group "programs"
    [
      test "variables of one name are one parameter, past the parameters"
        (fun () ->
          let prg = Codegen.linearize (one_name_twice ()) sm_89 in
          equal (list int) [ 1 ] (variable_slots prg));
      group "the estimates count the instructions, leaving out index arithmetic"
        (per_row ~only:compiles counts_its_instructions);
      cases "full_rewrite_to_sink lowers a kernel the same each time"
        ~id:(fun row -> row "name")
        (List.filter on_clang rows)
        lowers_the_same_twice;
      test
        "a device program's binary is its source compiled by the renderer's \
         compiler, its comments dropped, its kernel named symbol and its \
         parameters after their slots" (fun () ->
          let p =
            Codegen.to_program (planned (row_named "add_metal")) (metal ())
          in
          equal string
            (uncommented
               (renamed "args_24" ~into:"tolk_arg0"
                  (renamed "E_2_32_4" (source p))))
            (Uops.binary_of p));
      test
        "a host program runs as a launch of rig's host, with ten scalars past \
         the argument registers"
        ten_scalars;
      group "a split host program calls no function it does not define"
        (List.map
           (fun n ->
             test (Printf.sprintf "with %d inputs" n) (calls_only_its_own n))
           [ 1; 8; 100 ]);
      test "the argument of a program is its program information for the target"
        (fun () ->
          let k = Lazy.force add_kernel and r = metal () in
          let p = Codegen.to_program k r in
          (* its kernel before its arguments are packed *)
          let lowered = Codegen.full_rewrite_to_sink ~optimize:true k r in
          equal string
            (Format.asprintf "%a" Ops.pp_arg
               (Program
                  (Shape.program_info_of_sink ~target:metal_target lowered)))
            (program_info p));
    ]

(* Claims on the programs of recorded kernels *)

let instructions row = Ops.src (Ops.nth (program row) 1)
let count op uops = List.length (List.filter (is op) uops)
let alu uops = List.filter (fun u -> Op.Set.mem (Ops.op u) Op.Set.alu) uops
let in_space space u = Ops.addrspace u = Some space

let claim case name check =
  group
    (case ^ ": " ^ name)
    (per_row ~only:(fun row -> row "case" = case && compiles row) check)

let at_most bound what n =
  satisfies
    ~claim:(Printf.sprintf "%s at most %d" what bound)
    int
    (fun n -> n <= bound)
    n

(* The first memory an unoptimised program allocates for itself holds its
   accumulator. *)
let accumulates_in dt row =
  let own u = is Buffer u && (in_space Local u || in_space Reg u) in
  equal Dtypes.dtype dt (Ops.dtype (List.find own (instructions row)))

(* The first two stores outside registers: to local memory, then to the
   output. *)
let stores_outside_registers row =
  List.filter
    (fun u -> is Store u && not (in_space Reg (Ops.nth u 0)))
    (instructions row)

let stages_through_locals row =
  match stores_outside_registers row with
  | first :: last :: _ ->
      equal int ~msg:"lanes of the local store" 4
        (Shape.max_numel (Ops.nth first 1));
      satisfies ~claim:"the first store is to local memory" Uops.uop
        (fun u -> List.exists (in_space Local) (Ops.toposort ~calls:Enter u))
        first;
      equal int ~msg:"lanes of the global store" 1
        (Shape.max_numel (Ops.nth last 1));
      equal Dtypes.dtype Float32 (Ops.dtype (Ops.nth last 1));
      satisfies ~claim:"the last store is to a parameter" Uops.uop
        (fun u -> List.exists (is Param) (Ops.toposort ~calls:Enter u))
        last
  | stores ->
      failf "a local then a global store, not %d stores" (List.length stores)

let loops_as_written row =
  let order =
    List.filter_map
      (fun u ->
        if is Range u || is Store u || is End u then Some (Ops.op u) else None)
      (instructions row)
  in
  equal
    (list (Testable.make ~pp:Op.pp ~equal:Op.equal))
    Op.[ Range; Range; Store; End; Store; End ]
    order;
  let ranges = List.filter (is Range) (instructions row) in
  let ended =
    List.map (fun e -> Ops.nth e 1) (List.filter (is End) (instructions row))
  in
  equal (list Uops.uop) (List.rev ranges) ended

let launches_reversed row =
  let specials =
    List.filter (is Special) (instructions row)
    |> List.map (fun u ->
        match (Ops.arg u, Ops.vmax u) with
        | String name, `Int z -> (name, Bigint.to_int z + 1)
        | _ -> invalid_arg "a hardware index is named and bounded")
    |> List.sort_uniq compare
  in
  equal
    (list (pair string int))
    [ ("gidx0", 6); ("gidx1", 5); ("gidx2", 4) ]
    specials

let arange_without_phis row =
  let uops = instructions row in
  satisfies ~claim:"hardware indices or loops, not both" (list Uops.uop)
    (fun uops ->
      not (List.exists (is Special) uops && List.exists (is Range) uops))
    uops;
  equal int ~msg:"stores to registers" 0
    (List.length
       (List.filter (fun u -> is Store u && in_space Reg (Ops.nth u 0)) uops));
  at_most 2 "maximums" (count Max uops)

let wide u = Dtype.equal (Ops.dtype u) Int64 || Dtype.equal (Ops.dtype u) Uint64

let wide_alu row =
  List.length
    (List.filter wide
       (alu (Ops.toposort ~calls:Enter (Ops.nth (program row) 0))))

let estimated_ops row =
  match (kernel_info (Ops.nth (program row) 0)).estimates with
  | Some { ops = Int n; _ } -> n
  | _ -> invalid_arg "a program's estimates count its operations"

let claims =
  group "the programs of recorded kernels"
    [
      claim "load_dedup_upcast" "loads each element at most once" (fun row ->
          let loads = count Load (instructions row) in
          at_most 4 "loads" loads;
          greater ~msg:"loads" int ~than:0 loads);
      claim "zero_fold_upcast" "stacks two values without arithmetic"
        (fun row -> equal (list Uops.uop) [] (alu (instructions row)));
      claim "stack_select_noopt"
        "selects a stack's element through no division or remainder" (fun row ->
          equal (list Uops.uop) []
            (List.filter
               (fun u ->
                 List.mem (Ops.op u) Op.[ Div; Mod; Truncdiv; Truncmod ])
               (instructions row)));
      claim "reduce_upcast_unroll" "keeps no accumulator and stores once"
        (fun row ->
          let uops = instructions row in
          equal int ~msg:"register buffers" 0
            (List.length
               (List.filter (fun u -> is Buffer u && in_space Reg u) uops));
          equal int ~msg:"stores" 1 (count Store uops));
      claim "sum_acc_bool" "sums booleans in an int" (accumulates_in Int32);
      claim "sum_acc_short" "sums shorts in an int" (accumulates_in Int32);
      claim "sum_acc_half" "sums halves in a float" (accumulates_in Float32);
      claim "sum_acc_bf16" "sums bfloat16s in a float" (accumulates_in Float32);
      claim "matmul_acc_half" "accumulates in the half it asks for"
        (accumulates_in Float16);
      claim "upcast_with_locals_opts"
        "stores four lanes to local memory, then one float to the output"
        stages_through_locals;
      claim "dependent_loop_bound"
        "closes each loop after its stores, inner first" loops_as_written;
      claim "two_nested_range" "collapses the broadcast sum to one loop"
        (fun row -> equal int 1 (count Range (instructions row)));
      claim "three_nested_range" "collapses the broadcast sum to one loop"
        (fun row -> equal int 1 (count Range (instructions row)));
      claim "range_outer_op_before_phi_nested_range" "collapses to one loop"
        (fun row -> equal int 1 (count Range (instructions row)));
      claim "default_global_reversed" "launches the last axis first"
        launches_reversed;
      claim "where_fold" "folds the select of an assignment away" (fun row ->
          equal int 0 (count Where (instructions row)));
      claim "phi_arange_float" "computes an arange without accumulators"
        arange_without_phis;
      claim "phi_arange_negative" "computes an arange without accumulators"
        arange_without_phis;
      claim "phi_arange_255" "computes an arange without accumulators"
        arange_without_phis;
      claim "two_grouped_stores_local" "puts a barrier after each local store"
        (fun row ->
          let uops = instructions row in
          let local_store u = is Store u && in_space Local (Ops.nth u 0) in
          equal int
            (List.length (List.filter local_store uops))
            (count Barrier uops));
      claim "reduce_shapeless_const_unroll"
        "folds the sum of a constant over an unroll" (fun row ->
          let nodes = Ops.toposort ~calls:Enter (lowered row) in
          equal int ~msg:"reductions" 0 (count Reduce nodes);
          mem Dtypes.const (`Float 12.)
            (List.filter_map
               (fun u -> match Ops.arg u with Const c -> Some c | _ -> None)
               nodes));
      claim "long" "computes a long in 64 bits" (fun row ->
          greater ~msg:"64-bit operations" int ~than:0 (wide_alu row));
      claim "fancy_index" "indexes without 64-bit arithmetic" (fun row ->
          equal int 0 (wide_alu row));
      claim "cat" "concatenates in 20 operations an element" (fun row ->
          at_most (((2 * 1024) + 1) * 20) "operations" (estimated_ops row));
      claim "triu_noopt" "masks in 4 operations an element" (fun row ->
          at_most (4 * 256 * 256) "operations" (estimated_ops row));
      test "a kernel that lists no optimisation is compiled without any"
        (fun () ->
          let k = kernel_of "arange_clang" in
          let k =
            Ops.replace k ~arg:(Kernel (Ops.kernel_info ~opts_to_apply:[] ()))
          in
          let p = Codegen.to_program k sm_89 in
          equal (list Kernel_opts.opt) []
            (kernel_info (Ops.nth p 0)).applied_opts);
      test "a kernel named by its argument keeps its name" (fun () ->
          let k = kernel_of "arange_clang" in
          let k =
            Ops.replace k ~arg:(Kernel (Ops.kernel_info ~name:"custom" ()))
          in
          let p = Codegen.to_program k sm_89 in
          equal string "custom" (kernel_info (Ops.nth p 0)).name);
    ]

(* Claims on the lowered recorded kernels *)

let lowered_nodes row = Ops.toposort ~calls:Enter (lowered row)

let one_ending ending row =
  match List.filter (is ending) (lowered_nodes row) with
  | [ e ] -> e
  | es -> failf "one %a, not %d" Op.pp ending (List.length es)

let ends_with_a_barrier ending row =
  let e = one_ending ending row in
  let barrier = Ops.nth e 0 in
  equal (Testable.make ~pp:Op.pp ~equal:Op.equal) Op.Barrier (Ops.op barrier);
  equal int ~msg:"sources of the barrier" 1 (List.length (Ops.src barrier));
  not_equal
    (Testable.make ~pp:Op.pp ~equal:Op.equal)
    ~msg:"what the barrier waits on" Op.Barrier
    (Ops.op (Ops.nth barrier 0))

let slots_of op nodes =
  List.filter_map
    (fun u ->
      match Ops.arg u with
      | Param { slot; _ } when is op u -> Some slot
      | _ -> None)
    nodes
  |> List.sort compare

(* [nodes] hold [n] buffers, each of a slot of its own, and no allocation. *)
let numbered_apart n nodes =
  let slots = slots_of Buffer nodes in
  equal int ~msg:"buffers" n (List.length slots);
  equal int ~msg:"slots" n (List.length (List.sort_uniq compare slots));
  equal (list int) ~msg:"allocations" [] (slots_of Alloc nodes)

let weak u = Dtype.equal (Ops.dtype u) Weak_int

let lowering_claims =
  group "the lowered recorded kernels"
    [
      claim "shared_loop_barrier"
        "a loop that reads the local memory it writes ends with a barrier"
        (ends_with_a_barrier End);
      claim "shared_backedge_barrier"
        "so does an unbounded loop, which keeps its condition" (fun row ->
          ends_with_a_barrier Backedge row;
          let e = one_ending Backedge row in
          equal Uops.uop ~msg:"the condition"
            (Shape.param ~addrspace:Alu 2 Bool)
            (Ops.nth e 2));
      claim "shared_backedge_two_buffers"
        "a loop that reads another local buffer needs no barrier" (fun row ->
          not_equal
            (Testable.make ~pp:Op.pp ~equal:Op.equal)
            ~msg:"what the loop's end waits on" Op.Barrier
            (Ops.op (Ops.nth (one_ending Backedge row) 0)));
      claim "shared_backedge_barrier_kept"
        "a barrier already there is kept alone"
        (ends_with_a_barrier Backedge);
      claim "explicit_local_slots"
        "a local buffer, an accumulator and a staged buffer take a slot each"
        (fun row -> numbered_apart 3 (lowered_nodes row));
      claim "anonymous_local" "a local allocation is lowered to a buffer"
        (fun row -> numbered_apart 1 (lowered_nodes row));
      claim "weak_index_store" "leaves a weak type only to constants"
        (fun row ->
          equal (list Uops.uop) []
            (List.filter
               (fun u -> weak u && not (is Const u))
               (lowered_nodes row)));
      claim "negated_index" "computes on loads, never on addresses" (fun row ->
          let computes_on_an_address u =
            Op.Set.mem (Ops.op u) Op.Set.alu
            && List.exists (is Index) (Ops.src u)
          in
          equal (list Uops.uop) []
            (List.filter computes_on_an_address (lowered_nodes row)));
      claim "numbered_variables"
        "numbers variables after the buffers, a slot each" (fun row ->
          let variables =
            List.filter_map
              (fun u ->
                match Ops.arg u with
                | Param { slot; name = Some name; _ }
                  when is Param u && Shape.max_shape u = [] ->
                    Some (name, slot)
                | _ -> None)
              (lowered_nodes row)
          in
          equal (slist int compare) [ 1; 2 ] (List.map snd variables));
      claim "comparison_extrema" "folds comparisons with the bounds of a long"
        (fun row ->
          let bytes =
            List.map (fun i -> `Int (Bigint.of_int i)) [ 0; 1; 1; 0 ]
          in
          (* no variable is bound: none is left *)
          equal (list Kernel_opts.write)
            (List.mapi (fun i v -> (0, i, v)) bytes)
            (Interpreter.writes ~vars:[] ~buffers:[] (lowered row)));
    ]

(* Whole graphs *)

(* A sink of values lowered with a renderer that writes nothing, without
   checking the specification. *)
let plain = Renderer.v (target "" "" "")

let full_rewrite ?(ren = plain) uops =
  Setting.context
    [ B (Setting.spec, 0) ]
    (fun () ->
      Codegen.full_rewrite_to_sink
        (Ops.sink ~kernel:(Ops.kernel_info ()) uops)
        ren)

let apply_rewrite u = Ops.nth (full_rewrite [ u ]) 0

let const_value u =
  let u = if is Cast u then Ops.nth u 0 else u in
  match Ops.arg u with
  | Const c -> c
  | _ -> failf "a constant, not %a" Op.pp (Ops.op u)

let float_stack xs = Shape.stack (List.map (Ops.float ~dtype:Float32) xs)

let int_stack ?(dtype = Dtype.Int32) xs =
  Shape.stack (List.map (Ops.int ~dtype) xs)

let whole_graphs =
  let v = float_stack [ 1.; 2.; 3.; 4. ] in
  group "full_rewrite_to_sink folds whole graphs"
    [
      test "log2 of -1 is NaN and the reciprocal of 0 is infinity" (fun () ->
          match
            Ops.src
              (full_rewrite
                 [ Ops.log2 (Ops.float (-1.)); Ops.reciprocal (Ops.float 0.) ])
          with
          | [ log; recip ] ->
              equal Dtypes.const ~msg:"log2 (-1)" (`Float Float.nan)
                (const_value log);
              equal Dtypes.const ~msg:"1 / 0" (`Float Float.infinity)
                (const_value recip)
          | _ -> fail "two values");
      test "a lane of a vector is the lane's value" (fun () ->
          equal Uops.uop
            (apply_rewrite (Ops.nth v 2))
            (apply_rewrite (Ops.index v [ Ops.int 2 ])));
      test "a vector of lanes is the vector of their values" (fun () ->
          equal Uops.uop
            (apply_rewrite (Shape.stack [ Ops.nth v 2; Ops.nth v 3 ]))
            (apply_rewrite
               (Shape.stack
                  [ Ops.index v [ Ops.int 2 ]; Ops.index v [ Ops.int 3 ] ])));
      test "a vector of every lane of a vector is the vector" (fun () ->
          equal Uops.uop (apply_rewrite v)
            (apply_rewrite
               (Shape.stack (List.init 4 (fun i -> Ops.index v [ Ops.int i ])))));
      test "a comparison of lanes keeps the lanes apart" (fun () ->
          (* [lidx + 256 k < 2] holds only where [k] is 0, as [lidx] < 32 *)
          let lidx = Ops.special (Int 32) "lidx0" in
          let lhs =
            Ops.add
              (Shape.stack [ lidx; lidx; lidx; lidx ])
              (int_stack ~dtype:Weak_int [ 0; 256; 512; 768 ])
          in
          let no = Ops.bool false in
          equal Uops.uop
            (apply_rewrite
               (Shape.stack
                  [ Ops.lt lidx (Ops.int ~dtype:Weak_int 2); no; no; no ]))
            (apply_rewrite
               (Ops.lt lhs (int_stack ~dtype:Weak_int [ 2; 2; 2; 2 ]))));
      test "a bitcast of constants folds lane by lane" (fun () ->
          let bits =
            full_rewrite
              [ Ops.bitcast (int_stack [ -1; -0x80000000; 75 ]) Uint32 ]
          in
          let expected =
            full_rewrite
              [ int_stack ~dtype:Uint32 [ 0xffffffff; 0x80000000; 75 ] ]
          in
          equal (list Uops.uop) (Ops.src expected) (Ops.src bits));
      test "a cast of constants folds lane by lane" (fun () ->
          equal (list Uops.uop)
            (Ops.src (full_rewrite [ float_stack [ 1.; 2. ] ]))
            (Ops.src (full_rewrite [ Ops.cast (int_stack [ 1; 2 ]) Float32 ])));
    ]

(* Instructions of values *)

(* The instructions of the kernel that computes [uops], each of their ranges
   ended, lowered for [ren] without optimising. *)
let instructions_of ?(ren = sm_89) uops =
  let sink = Ops.sink uops in
  let sink = Ops.end_ sink (Ops.Nodes.to_list (Ops.ranges sink)) in
  let kernel =
    Ops.sink ~kernel:(Ops.kernel_info ~opts_to_apply:[] ()) [ sink ]
  in
  Codegen.line_rewrite
    (Linearizer.linearize (Codegen.full_rewrite_to_sink kernel ren))
    Codegen.pm_linearize_cleanups ()

let ops uops = List.map Ops.op uops
let op = Testable.make ~pp:Op.pp ~equal:Op.equal
let has o uops = mem op o (ops uops)

let lacks o uops =
  equal int ~msg:(Format.asprintf "%a" Op.pp o) 0 (count o uops)

(* The instructions in the first branch of [uops], up to its end. *)
let in_branch uops =
  let branch = List.find (is If) uops in
  let closes u = is Endif u && List.memq branch (Ops.src u) in
  let rec until_end = function
    | [] -> failwith "a branch ends"
    | u :: _ when closes u -> []
    | u :: rest -> u :: until_end rest
  in
  let rec from = function
    | [] -> []
    | u :: rest -> if u == branch then until_end rest else from rest
  in
  from uops

let gated_store_in_its_branch stores =
  let inside = in_branch (instructions_of ~ren:(metal ()) stores) in
  match List.filter (is Store) inside with
  | [ st ] -> equal int ~msg:"sources of the store" 2 (List.length (Ops.src st))
  | stores -> failf "one store in the branch, not %d" (List.length stores)

let gidx0 = Ops.special (Int 4) "gidx0"
let forty_two = Ops.cast (Ops.float 42.) Float32

let gated_index slot =
  Ops.index
    (Shape.param ~shape:[ Int 8 ] slot Float32)
    [ Shape.valid (Ops.mul gidx0 (Ops.int 2)) (Ops.lt gidx0 (Ops.int 1)) ]

let loaded ?(slot = 0) ?(size = 3) dt i =
  Ops.index (Shape.param ~shape:[ Int size ] slot dt) [ Ops.int i ]

(* CUDA's operations on a target whose instructions tolk selects. *)
let selecting = instructing "test_codegen_toy"

(* CUDA's operations without a maximum. *)
let without_max =
  Renderer.v
    ~operations:(Op.Set.diff sm_89.operations (Op.Set.of_list [ Max ]))
    (target "" "" "")

let gated_stores =
  group "gated stores"
    [
      test "a store gated by its index is the one store in a branch" (fun () ->
          gated_store_in_its_branch [ Ops.store (gated_index 0) forty_two ]);
      test "an ungated store beside it stays out of the branch" (fun () ->
          let ungated =
            Ops.index
              (Shape.param ~shape:[ Int 8 ] 1 Float32)
              [ Ops.mul gidx0 (Ops.int 2) ]
          in
          gated_store_in_its_branch
            [ Ops.store (gated_index 0) forty_two; Ops.store ungated forty_two ]);
    ]

(* [O[i] = p[i] + 1] over [i < 10], [p] the positive part of 7 halves held as
   floats, padded by one element before and two after: the pad selects 0 where
   its index is masked. *)
let padded_positive_part () =
  let i = Ops.range ~axis_type:Weak (Int 10) [ 0 ] in
  let inside = Ops.O.((i >= Ops.int 1) land (i < Ops.int 8)) in
  let at = Shape.valid Ops.O.(i - Ops.int 1) inside in
  let half = Ops.index (Shape.param ~shape:[ Int 7 ] 1 Float16) [ at ] in
  let x = Ops.cast half Float32 in
  let zero = Ops.float ~dtype:Float32 0. in
  let positive = Ops.alu zero Max [ x ] in
  let out = Shape.param ~shape:[ Int 10 ] 0 Float32 in
  let v = Ops.add (Ops.where inside positive zero) (Ops.int 1) in
  [ Ops.store (Ops.index out [ i ]) v ]

(* [O[i] = xs[ids[ids[i]] + ids[i]]] over [i < 8], each read 0 outside its
   storage: a gate bounds the sum of two loads. *)
let gathered_at_a_sum () =
  let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let read slot dt at =
    let inside = Ops.O.((at >= int 0) land (at < int 16)) in
    Ops.index (Shape.param ~shape:[ Int 16 ] slot dt) [ Shape.valid at inside ]
  in
  let id at = Ops.cast (read 1 Int32 at) Weak_int in
  let x = read 2 Float32 Ops.O.(id (id i) + id i) in
  let out = Ops.index (Shape.param ~shape:[ Int 8 ] 0 Float32) [ i ] in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ (Ops.store out x) [ i ] ]

(* [O[a]], a lane for each [a < 3], is the sum over [r < 4] of the elements of
   [xs] at [8 ids[a] + (3 r + a) // 4] where that quotient is less than 2. *)
let gathered_below_a_quotient () =
  let a = Ops.range ~axis_type:Weak (Int 3) [ 0 ] in
  let r = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
  let id = Ops.index (Shape.param ~shape:[ Int 3 ] 1 Int32) [ a ] in
  let quotient = Ops.O.(((r * int 3) + a) // int 4) in
  let inside = Ops.O.(quotient < int 2) in
  let at = Ops.O.((Ops.cast id Weak_int * int 8) + quotient) in
  let xs = Shape.param ~shape:[ Int 64 ] 2 Float32 in
  let x = Ops.index xs [ Shape.valid at inside ] in
  let zero = Ops.float ~dtype:Float32 0. in
  let sum = Ops.reduce (Ops.where inside x zero) Add [ r ] in
  let lanes =
    Opt.Split { axis = 0; amount = 3; target = Upcast; top = false }
  in
  let out = Ops.index (Shape.param ~shape:[ Int 3 ] 0 Float32) [ a ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ lanes ] ())
    [ Ops.end_ (Ops.store out sum) [ a ] ]

let gated_loads =
  group "gated loads"
    [
      (* below 2, [(3 r + 2) // 4] is [r]: lanes 0 and 1 alone divide *)
      test "a lane's gate folds the quotient that it bounds" (fun () ->
          let low =
            Codegen.full_rewrite_to_sink (gathered_below_a_quotient ()) plain
          in
          equal int ~msg:"divisions" 2
            (count Truncdiv (Ops.toposort ~calls:Skip low)));
      test "a gather at the sum of two loaded indices reads its elements"
        (fun () ->
          let k = gathered_at_a_sum () in
          let prg = Codegen.to_program k (Lazy.force host) in
          let out = List.assoc 0 (Run.on_host prg (Kernel_opts.inputs k)) in
          equal (list Kernel_opts.write) (Kernel_opts.writes k)
            (List.mapi (fun i v -> (0, i, v)) (Array.to_list out)));
      test "a pad of a positive part gates its load alone" (fun () ->
          let uops = instructions_of (padded_positive_part ()) in
          equal int ~msg:"selections, the maximum's" 1 (count Where uops);
          let gated u = Ops.op u = Load && List.length (Ops.src u) = 3 in
          equal int ~msg:"gated loads" 1 (List.length (List.filter gated uops)));
    ]

let divisions =
  let power_of_two dt =
    let uops =
      instructions_of [ Ops.alu (loaded dt 2) Truncdiv [ Ops.int 2 ] ]
    in
    has Shr uops;
    lacks Truncdiv uops
  in
  let dtype_cases name dts f =
    cases name ~id:(Format.asprintf "%a" Dtype.pp) dts f
  in
  group "divisions"
    [
      dtype_cases "a division by a power of two is a shift" [ Int32; Uint32 ]
        power_of_two;
      dtype_cases "a floor remainder by a power of two is a mask"
        [ Int32; Uint32 ] (fun dt ->
          let uops =
            instructions_of [ Ops.alu (loaded ~size:9 dt 8) Mod [ Ops.int 8 ] ]
          in
          has And uops;
          lacks Truncmod uops;
          lacks Mod uops);
      test "a maximum proves its dividend positive before it is decomposed"
        (fun () ->
          let uops =
            instructions_of ~ren:without_max
              [ Ops.O.(Ops.maximum (loaded Int32 2) (int 0) // int 3) ]
          in
          lacks Max uops;
          lacks Truncmod uops);
      test "a dividend that can wrap keeps the correction of a floor division"
        (fun () ->
          (* max x 0 + 1, negative at the greatest int, where int32 wraps *)
          let x =
            Ops.add (Ops.maximum (loaded Int32 2) (Ops.int 0)) (Ops.int 1)
          in
          has Truncmod (instructions_of ~ren:without_max [ Ops.O.(x // int 3) ]));
      dtype_cases "a floor division by a power of two is a shift"
        [ Int32; Uint32; Int64; Uint64 ] (fun dt ->
          let uops =
            instructions_of [ Ops.alu (loaded dt 2) Div [ Ops.int 2 ] ]
          in
          has Shr uops;
          lacks Truncdiv uops;
          lacks Truncmod uops;
          lacks Div uops);
      cases "an unsigned floor division is a truncating one"
        ~id:(Format.asprintf "%a" Op.pp) [ Op.Div; Mod ] (fun o ->
          let uops =
            instructions_of
              [
                Ops.alu (loaded ~slot:0 Uint32 2) o [ loaded ~slot:1 Uint32 2 ];
              ]
          in
          lacks Cmplt uops;
          equal int 1 (count Truncdiv uops + count Truncmod uops));
      test "in instructions, a division and a remainder by 3 multiply and shift"
        (fun () ->
          let by_3 o =
            instructions_of ~ren:selecting
              [ Ops.alu (loaded ~size:4 Uint32 3) o [ Ops.int 3 ] ]
          in
          let div = by_3 Truncdiv and rem = by_3 Truncmod in
          has Shr div;
          lacks Truncdiv div;
          has Shr rem;
          lacks Truncmod rem);
      cases "in instructions, by -3 multiplies and shifts as by 3"
        ~id:(Format.asprintf "%a" Op.pp) [ Op.Truncdiv; Truncmod ] (fun o ->
          let uops =
            instructions_of ~ren:selecting
              [ Ops.alu (loaded ~size:4 Int32 3) o [ Ops.int (-3) ] ]
          in
          has Shr uops;
          lacks o uops);
      cases "a division by zero is no shift" ~id:(Format.asprintf "%a" Op.pp)
        [ Op.Truncdiv; Truncmod ] (fun o ->
          lacks Shr
            (instructions_of ~ren:selecting
               [
                 Ops.alu
                   (Ops.range ~axis_type:Weak (Int 20) [ 0 ])
                   o
                   [ Ops.int 0 ];
               ]));
      test "a remainder the fast division declines stays a remainder" (fun () ->
          let remainder x d =
            instructions_of ~ren:selecting [ Ops.alu x Truncmod [ d ] ]
          in
          has Truncmod
            (remainder
               (Ops.range ~axis_type:Weak (Int 30) [ 0 ])
               (loaded ~size:4 Int32 0));
          has Truncmod
            (remainder (loaded ~size:4 Uint64 0) (Ops.int ~dtype:Uint64 3)));
      test "a division of 0 or 1 by 3 is 0" (fun () ->
          let x =
            Ops.variable ~dtype:Int32 "x" (`Int Bigint.zero) (`Int Bigint.one)
          in
          let lowered =
            full_rewrite ~ren:selecting [ Ops.alu x Truncdiv [ Ops.int 3 ] ]
          in
          List.iter
            (fun v ->
              equal Dtypes.const ~msg:(string_of_int v) (`Int Bigint.zero)
                (Interpreter.eval
                   ~vars:[ ("x", `Int (Bigint.of_int v)) ]
                   (Ops.nth lowered 0)))
            [ 0; 1 ]);
      test "a division by 7 times 64 shifts out the 64 first, in 32 bits"
        (fun () ->
          let r = Ops.range ~axis_type:Weak (Int (1 lsl 20)) [ 0 ] in
          let uops =
            instructions_of ~ren:selecting
              [ Ops.div ~rounding:`Floor r (Ops.int (7 * 64)) ]
          in
          equal (list Uops.uop) [] (List.filter wide uops);
          lacks Truncdiv uops);
      test "a target with a compiler keeps a division by 3" (fun () ->
          let uops =
            instructions_of
              [ Ops.alu (loaded ~size:4 Uint32 3) Truncdiv [ Ops.int 3 ] ]
          in
          lacks Shr uops;
          has Truncdiv uops);
    ]

(* Range shrinking *)

(* The ranges left after lowering [uops] that count trips, each range they leave
   open ended, without optimising, and the constant a range of [n] iterations
   ends at once lowered. *)
let ranges_left uops =
  let sink = Ops.sink uops in
  let ended = Ops.end_ sink (Ops.Nodes.to_list (Ops.ranges sink)) in
  Setting.context
    [ B (Setting.noopt, true) ]
    (fun () ->
      List.filter
        (fun u -> is Range u && not (is_branch u))
        (Ops.toposort ~calls:Enter (full_rewrite [ ended ])))

let lowered_end n =
  Setting.context
    [ B (Setting.noopt, true) ]
    (fun () -> Ops.nth (full_rewrite [ Ops.int ~dtype:Int32 n ]) 0)

let ends_at n uops =
  match ranges_left uops with
  | [ r ] -> equal Uops.uop (lowered_end n) (Ops.nth r 0)
  | rs -> failf "one range, not %d" (List.length rs)

(* Its trips run in turn, so it stays a loop once ended. *)
let r = Ops.range ~axis_type:Loop (Int 204) [ 0 ]
let param ?(size = 1024) slot = Shape.param ~shape:[ Int size ] slot Float32
let one = Ops.float ~dtype:Float32 1.

(* [gated_store ~slot bound] stores [1.] at [r] of [slot] where [r < bound]. *)
let gated_store ?(slot = 0) bound =
  Ops.store
    (Ops.index (param slot) [ Shape.valid r (Ops.lt r (Ops.int bound)) ])
    one

let range_shrinking =
  let x = Ops.where (Ops.lt r (Ops.int 4)) (Ops.float 1.) Ops.invalid in
  let out = param ~size:204 0 in
  group "range shrinking"
    [
      test "a range a store guards by r < 4 ends at 4" (fun () ->
          ends_at 4 [ gated_store 4 ]);
      test "guards of 4 and 8 end it at 8" (fun () ->
          ends_at 8 [ gated_store 4; gated_store ~slot:1 8 ]);
      test "a guard past its end leaves it" (fun () ->
          ends_at 204 [ gated_store 300 ]);
      test "a store without a guard leaves it" (fun () ->
          let unguarded = Ops.store (Ops.index (param ~size:204 1) [ r ]) one in
          ends_at 204 [ gated_store 4; unguarded ]);
      test "a read without a guard leaves its store's guard" (fun () ->
          let read = Ops.load (Ops.index (param ~size:204 1) [ r ]) [] in
          ends_at 4
            [
              Ops.store
                (Ops.index (param 0) [ Shape.valid r (Ops.lt r (Ops.int 4)) ])
                read;
            ]);
      test "a reduction over it leaves it" (fun () ->
          let summed =
            Ops.reduce
              (Ops.after (Ops.cast r Float32) [ gated_store 4 ])
              Add [ r ]
          in
          ends_at 204
            [ Ops.store (Ops.index (param ~size:1 1) [ Ops.int 0 ]) summed ]);
      test "a guard of 1 removes it" (fun () ->
          equal (list Uops.uop) [] (ranges_left [ gated_store 1 ]));
      test "a store of a value valid where r < 4 ends it at 4" (fun () ->
          ends_at 4
            [
              Ops.store (Ops.index out [ r ])
                (Ops.where (Ops.lt r (Ops.int 4)) x Ops.invalid);
            ]);
      test "so does its flipped selection" (fun () ->
          ends_at 4
            [
              Ops.store (Ops.index out [ r ])
                (Ops.where (Ops.ge r (Ops.int 4)) Ops.invalid x);
            ]);
    ]

(* A C compiler takes a float's maximum as a selection, whose bounds fold the
   gate after lanes have merged: 2 are stored at once, and 17 in a loop. *)
let stored_nowhere =
  let of_a_store = Op.Set.of_list [ Op.Store; Op.Load; Op.Range; Op.End ] in
  let left u = Op.Set.mem (Ops.op u) of_a_store in
  cases "nothing is left of a store that no trip reaches"
    [ (2, false); (2, true); (17, false); (17, true) ]
    ~id:(fun (n, summed) ->
      Printf.sprintf "%d %s" n (if summed then "sums" else "constants"))
    (fun (n, summed) ->
      let k = Selection_kernels.stored_nowhere ~summed Uint8 n in
      let r = Cstyle.clang (target "CPU" "CLANG" "x86_64,x86-64-v3") in
      let lowered = Codegen.full_rewrite_to_sink k.sink r in
      equal (list Uops.uop) []
        (List.filter left (Ops.toposort ~calls:Skip lowered)))

(* Two stores run in loops of 8 trips, whose remainder by 4 one of them reads:
   that one stores nowhere, and leaves no load and no loop. *)
let read_for_no_store =
  let param slot dt = Shape.param ~shape:[ Int 16 ] slot dt in
  let load b i = Ops.load (Ops.index b [ i ]) [] in
  let j = Ops.range ~axis_type:Loop (Int 8) [ 1 ] in
  let dead ?(before = []) j =
    let flag = load (param 2 Uint8) j in
    let never = Ops.lt flag (Shape.const_like flag (`Int Bigint.zero)) in
    Ops.store
      (Ops.index (param 4 Int64) [ Shape.valid j never ])
      (load (Ops.after (param 3 Int64) before) Ops.O.(j % Ops.int 4))
  in
  cases "nothing is left of what a store that no trip reaches read" ~id:fst
    [
      ( "in a loop of both",
        fun live -> Ops.(end_ (group [ live; dead j ]) [ j ]) );
      ( "in a loop of its own",
        fun live -> Ops.(group [ end_ live [ j ]; end_ (dead j) [ j ] ]) );
      ( "in a loop after the other's",
        fun live ->
          let k = Ops.range ~axis_type:Loop (Int 8) [ 2 ] in
          Ops.(end_ (dead ~before:[ end_ live [ j ] ] k) [ k ]) );
    ]
    (fun (_, looped) ->
      let i = Ops.range ~axis_type:Loop (Int 2) [ 0 ] in
      let row = Ops.O.((i * Ops.int 8) + j) in
      let live =
        Ops.store (Ops.index (param 0 Int64) [ row ]) (load (param 1 Int64) j)
      in
      let kernel = Ops.kernel_info ~name:"dead" ~opts_to_apply:[] () in
      let sink = Ops.sink ~kernel [ Ops.end_ (looped live) [ i ] ] in
      let r = Cstyle.clang (target "CPU" "CLANG" "x86_64,x86-64-v3") in
      let lowered = Codegen.full_rewrite_to_sink sink r in
      let all o =
        List.filter (fun u -> Ops.op u = o) (Ops.toposort ~calls:Skip lowered)
      in
      let slot u = (Ops.param_arg_of (Ops.buf_uop (Ops.nth u 0))).slot in
      equal
        (pair (list int) int)
        ([ 1 ], 2)
        (List.map slot (all Load), List.length (all Range)))

(* A loop that does nothing, over as many trips as an effect before it stores:
   the effect stays, in the loop it runs in. *)
let length_of_no_store =
  let int32 = Ops.int ~dtype:Int32 in
  let count = Shape.param ~shape:[ Int 4 ] 0 Dtype.Int32 in
  let out = Shape.param ~shape:[ Int 16 ] 1 Dtype.Int32 in
  let other = Shape.param ~shape:[ Int 1 ] 2 Dtype.Int32 in
  let i = Ops.range ~axis_type:Loop (Int 4) [ 0 ] in
  (* A loop of as many trips as [count] holds at [at], once stored there. *)
  let counted at =
    let place = Ops.index count [ at ] in
    let st = Ops.store place Ops.O.(Ops.load place [] + int32 1) in
    let trips = Ops.load (Ops.index (Ops.after count [ st ]) [ at ]) [] in
    Ops.range ~dtype:Int32 ~axis_type:Loop (Sym trips) [ 1 ]
  in
  let nowhere b = Ops.store (Ops.index b [ Ops.invalid ]) (int32 1) in
  let once = counted (Ops.int 0) and each = counted i in
  let second = Ops.store (Ops.index other [ Ops.int 0 ]) (int32 7) in
  cases "the effects that the length of a loop of no effect waits for stay"
    ~id:(fun (name, _, _, _) -> name)
    [
      ( "the store reads the trip",
        Ops.end_ (Ops.store (Ops.index out [ once ]) Ops.invalid) [ once ],
        [ 0 ],
        0 );
      ("it reads none", Ops.end_ (nowhere out) [ once ], [ 0 ], 0);
      ( "it waits for another",
        Ops.end_ (nowhere (Ops.after out [ second ])) [ once ],
        [ 0; 2 ],
        0 );
      ( "in an outer loop's trips",
        Ops.end_ (Ops.end_ (nowhere out) [ each ]) [ i ],
        [ 0 ],
        1 );
      ( "in those of a loop ended with it",
        Ops.end_ (nowhere out) [ each; i ],
        [ 0 ],
        1 );
      ( "in those of a loop ended with it, after another",
        Ops.end_ (nowhere (Ops.after out [ second ])) [ each; i ],
        [ 0; 2 ],
        1 );
    ]
    (fun (_, ended, stored, loops) ->
      let kernel = Ops.kernel_info ~name:"length" ~opts_to_apply:[] () in
      let sink = Ops.sink ~kernel [ ended ] in
      let r = Cstyle.clang (target "CPU" "CLANG" "x86_64,x86-64-v3") in
      let lowered = Codegen.full_rewrite_to_sink sink r in
      equal int ~msg:"open loops" 0 (Ops.Nodes.cardinal (Ops.ranges lowered));
      let left = Ops.toposort ~calls:Skip lowered in
      let all o = List.filter (fun u -> Ops.op u = o) left in
      let slot u = (Ops.param_arg_of (Ops.buf_uop (Ops.nth u 0))).slot in
      equal
        (pair (list int) int)
        (stored, loops)
        ( List.sort Int.compare (List.map slot (all Store)),
          List.length (all Range) ))

(* Small nests: rows [i] of cells [j], some of which store nothing. *)
type nest = {
  counter : Dtype.t;
  given : int array;  (** What each row stores as its count. *)
  is_counted : bool;  (** Over that many cells, and otherwise over 3. *)
  before : [ `Nothing | `A_row | `A_cell ];  (** An effect, and where. *)
  store : [ `Live | `Nowhere | `No_value | `Never ];
  ended : [ `At_once | `One_by_one | `Before_another ];
      (** One end closes both loops, or each has its own, the inner maybe before
          an effect of the row, which reads what the store left. *)
}

let nest_columns = 4

let pp_nest ppf n =
  Format.fprintf ppf "%a, rows of %a%s, %s before a store %s, ended %s" Dtype.pp
    n.counter
    (Testable.pp (array int))
    n.given
    (if n.is_counted then "" else " but 3 cells each")
    (match n.before with
    | `Nothing -> "nothing"
    | `A_row -> "an effect of the row"
    | `A_cell -> "an effect of the cell")
    (match n.store with
    | `Live -> "of each cell"
    | `Nowhere -> "to nowhere"
    | `No_value -> "of no value"
    | `Never -> "at no trip")
    (match n.ended with
    | `At_once -> "at once"
    | `One_by_one -> "one by one"
    | `Before_another -> "before an effect of the row")

let nests =
  let open Gen in
  with_pp pp_nest
    (let+ counter = of_list ~pp:Dtype.pp Dtype.[ Weak_int; Int32 ]
     and+ given = array ~size:(int_range 1 3) (int_range 0 (nest_columns - 1))
     and+ is_counted = bool
     and+ before = of_list [ `Nothing; `A_row; `A_cell ]
     and+ store = of_list [ `Live; `Nowhere; `No_value; `Never ]
     and+ ended = of_list [ `At_once; `One_by_one; `Before_another ] in
     { counter; given; is_counted; before; store; ended })

let nest_kernel n =
  let rows = Array.length n.given in
  let int32 = Ops.int ~dtype:Int32 and as_int u = Ops.cast u Int32 in
  let buffer slot n = Shape.param ~shape:[ Int n ] slot Dtype.Int32 in
  let cells slot = buffer slot (rows * nest_columns) in
  let loop size id = Ops.range ~dtype:n.counter ~axis_type:Loop size [ id ] in
  let i = loop (Int rows) 0 in
  let trips =
    if not n.is_counted then Ops.Int 3
    else
      let count = buffer 0 rows in
      let given = Ops.load (Ops.index (buffer 3 rows) [ i ]) [] in
      let st = Ops.store (Ops.index count [ i ]) given in
      let held = Ops.load (Ops.index (Ops.after count [ st ]) [ i ]) [] in
      Ops.Sym (Ops.cast held n.counter)
  in
  let j = loop trips 1 in
  let row = Ops.O.(i * Ops.int nest_columns) in
  let cell = Ops.O.(row + j) in
  let effect_at place v = [ Ops.store (Ops.index (cells 2) [ place ]) v ] in
  let before =
    match n.before with
    | `Nothing -> []
    | `A_row -> effect_at row (int32 7)
    | `A_cell -> effect_at cell Ops.O.(as_int j + int32 9)
  in
  let out = Ops.after (cells 1) before in
  let at place = Ops.index out [ place ] and v = Ops.O.(as_int j + int32 1) in
  let st =
    match n.store with
    | `Live -> Ops.store (at cell) v
    | `Nowhere -> Ops.store (at Ops.invalid) v
    | `No_value -> Ops.store (at cell) Ops.invalid
    | `Never -> Ops.store (at (Shape.valid cell Ops.O.(j < Ops.int 0))) v
  in
  let ended =
    match n.ended with
    | `At_once -> Ops.end_ st [ j; i ]
    | `One_by_one -> Ops.end_ (Ops.end_ st [ j ]) [ i ]
    | `Before_another ->
        let left = Ops.after (cells 1) [ Ops.end_ st [ j ] ] in
        let read = Ops.load (Ops.index left [ row ]) [] in
        Ops.end_ (Ops.store (Ops.index (buffer 4 rows) [ i ]) read) [ i ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"nest" ()) [ ended ]

(* What the loops of [n] leave in its buffers, each full of -1 before. *)
let nest_leaves n =
  let rows = Array.length n.given in
  let count = Array.make rows (-1) in
  let out = Array.make (rows * nest_columns) (-1) in
  let effects = Array.copy out and another = Array.copy count in
  let row i trips =
    if n.is_counted then count.(i) <- trips;
    if n.before = `A_row then effects.(i * nest_columns) <- 7;
    for j = 0 to (if n.is_counted then trips else 3) - 1 do
      let cell = (i * nest_columns) + j in
      if n.before = `A_cell then effects.(cell) <- j + 9;
      if n.store = `Live then out.(cell) <- j + 1
    done;
    if n.ended = `Before_another then another.(i) <- out.(i * nest_columns)
  in
  Array.iteri row n.given;
  [ (0, count); (1, out); (2, effects); (4, another) ]

let nests_store name renderer =
  prop ~count:150 ("a nest of loops stores what its trips do, by " ^ name) nests
    (fun n ->
      let is_dead = n.store <> `Live in
      cover "an effect in both loops of a store that writes nothing"
        (is_dead && n.ended = `At_once && n.before = `A_cell);
      cover "an effect after a loop of as many trips as its row says"
        (n.is_counted && n.counter = Weak_int && n.ended = `Before_another);
      cover "a count that only a loop of no effect waits for"
        (is_dead && n.is_counted && n.before = `Nothing);
      cover "a weak counter of an effect's loop"
        (is_dead && n.before = `A_cell && n.counter = Weak_int);
      cover "a row of no trip" (n.is_counted && Array.mem 0 n.given);
      let value v = `Int (Bigint.of_int v) in
      let leaves = nest_leaves n in
      let before (slot, a) = (slot, Array.map (fun _ -> value (-1)) a) in
      let buffers = (3, Array.map value n.given) :: List.map before leaves in
      let left =
        Run.on_host (Codegen.to_program (nest_kernel n) (renderer ())) buffers
      in
      (* A buffer that no store writes is no parameter. *)
      let held (slot, _) =
        let before = List.assoc slot buffers in
        Option.value (List.assoc_opt slot left) ~default:before
      in
      equal
        (list (array Dtypes.value))
        (List.map (fun (_, a) -> Array.map value a) leaves)
        (List.map held leaves))

(* Rows [i] of two loops that one end closes, the inner of [i + 1] trips, and no
   trip reads either's counter: they may run as one loop, whose length reads [i]
   too. *)
let counts_trips_of_two name renderer =
  cases
    ("two loops in one end run as many trips as their row says, by " ^ name)
    ~id:fst
    [ ("weak counters", Dtype.Weak_int); ("int32 counters", Dtype.Int32) ]
    (fun (_, dtype) ->
      let loop n id = Ops.range ~dtype ~axis_type:Loop n [ id ] in
      let i = loop (Int 3) 0 and a = loop (Int 2) 1 in
      let b = loop (Sym (Ops.add i (Ops.int ~dtype 1))) 2 in
      let int32 = Ops.int ~dtype:Int32 in
      let out = Shape.param ~shape:[ Int 3 ] 0 Dtype.Int32 in
      let cell = Shape.placeholder ~slot:9 ~addrspace:Reg [ 1 ] Dtype.Int32 in
      let at deps = Ops.index (Ops.after cell deps) [ Ops.int 0 ] in
      let start = Ops.store (at [ i ]) (int32 0) in
      let trip = at [ start; a; b ] in
      let count = Ops.store trip Ops.O.(Ops.load trip [] + int32 1) in
      let counted = Ops.load (at [ Ops.end_ count [ a; b ] ]) [] in
      let row = Ops.end_ (Ops.store (Ops.index out [ i ]) counted) [ i ] in
      let sink = Ops.sink ~kernel:(Ops.kernel_info ~name:"counts" ()) [ row ] in
      let values = Array.map (fun v -> `Int (Bigint.of_int v)) in
      let left =
        Run.on_host
          (Codegen.to_program sink (renderer ()))
          [ (0, values [| 0; 0; 0 |]) ]
      in
      equal (array Dtypes.value) (values [| 2; 4; 6 |]) (List.assoc 0 left))

(* Kernels over 35 trips [r] where a loop holds another over its own range, in a
   value or in what a value waits for, and what each stores at the cell 0 of the
   buffer 0, and in the buffer 2, where the buffer 1 holds each cell's own
   number. Those after a loop wait for it to store twice as much in the buffer
   2, which the others do not take. *)
let loops_over_one_range =
  let int32 = Ops.int ~dtype:Int32 in
  let r = Ops.range ~axis_type:Weak (Int 35) [ 0 ] in
  let cells slot = Shape.param ~shape:[ Int 35 ] slot Dtype.Int32 in
  let at cells i = Ops.load (Ops.index cells [ i ]) [] in
  let x = at (cells 1) r and early = Ops.O.(r < Ops.int 2) in
  let twice = Ops.store (Ops.index (cells 2) [ r ]) Ops.O.(x + x) in
  let stored = Ops.after (cells 2) [ Ops.end_ twice [ r ] ] in
  let where_early u = Ops.where early u (int32 0) in
  let sum u = Ops.reduce u Op.Add [ r ] in
  let greatest u = Ops.reduce u Op.Max [ r ] in
  let trip = Ops.cast r Dtype.Int32 in
  let is_open = Ops.O.(int32 0 < at (cells 1) (Ops.int 0)) in
  let one v = Ops.store (Ops.index (cells 0) [ Ops.int 0 ]) v in
  let doubled = Int.mul 2 in
  let alone n = [ (0, fun i -> if i = 0 then n else 0) ] in
  let after n = alone n @ [ (2, doubled) ] in
  [
    ( "a maximum of terms that turn and a sum",
      one (greatest Ops.O.(where_early (at (cells 1) (Ops.int 1)) + sum x)),
      alone 596 );
    ( "a maximum under the condition of another",
      one (greatest (where_early (greatest (where_early Ops.O.(trip + trip))))),
      alone 2 );
    ( "a maximum of terms that turn, after a loop",
      one (greatest (where_early (at stored (Ops.int 34)))),
      after 68 );
    ( "a sum longer than its lanes, after a loop",
      one (sum (at stored r)),
      after 1190 );
    ( "a maximum under a closed gate, after a loop",
      one (Ops.where is_open (greatest (at stored r)) (int32 0)),
      after 0 );
  ]

let keeps_a_range_apart name renderer =
  cases
    ("a loop inside another over its range runs trips of its own, by " ^ name)
    ~id:(fun (name, _, _) -> name)
    loops_over_one_range
    (fun (_, effect_, want) ->
      let sink =
        Ops.sink ~kernel:(Ops.kernel_info ~name:"loops" ()) [ effect_ ]
      in
      let cells f = Array.init 35 (fun i -> `Int (Bigint.of_int (f i))) in
      let left =
        Run.on_host
          (Codegen.to_program sink (renderer ()))
          [ (1, cells Fun.id) ]
      in
      equal
        (list (pair int (array Dtypes.value)))
        (List.map (fun (slot, f) -> (slot, cells f)) want)
        (List.sort
           (fun (a, _) (b, _) -> Int.compare a b)
           (List.remove_assoc 1 left)))

(* A loop doubles a row of [n] cells, which vectors leave lanes of, and another
   over its range adds to each cell's own number the cell doubled, or what a
   store between the two loops leaves of the row. *)
let loops_in_turn name renderer =
  let after_a_store f n x r =
    let filled = Shape.param ~shape:[ Int 1 ] 2 Dtype.Int32 in
    let cell = Ops.index filled [ Ops.int 0 ] in
    let store = Ops.store cell (f n x r) in
    Ops.load (Ops.index (Ops.after filled [ store ]) [ Ops.int 0 ]) []
  in
  let load x i = Ops.load (Ops.index x [ i ]) [] in
  let forms =
    [
      ("its cell", (fun _ -> load), fun _ i -> 2 * i);
      ( "the last cell",
        after_a_store (fun n x _ -> load x (Ops.int (n - 1))),
        fun n _ -> 2 * (n - 1) );
      ( "the row's sum",
        after_a_store (fun _ x r -> Ops.reduce (load x r) Op.Add [ r ]),
        fun n _ -> n * (n - 1) );
    ]
  in
  cases
    ("a loop after another over a row that vectors leave lanes of, by " ^ name)
    ~id:(fun ((form, _, _), n) -> Printf.sprintf "%s of %d" form n)
    (List.concat_map (fun f -> List.map (fun n -> (f, n)) [ 3; 9; 35 ]) forms)
    (fun ((_, read, value), n) ->
      let r = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
      let row slot = Shape.param ~shape:[ Int n ] slot Dtype.Int32 in
      let store slot v =
        Ops.end_ (Ops.store (Ops.index (row slot) [ r ]) v) [ r ]
      in
      let doubled = store 0 Ops.O.(load (row 0) r + load (row 0) r) in
      let given = read n (Ops.after (row 0) [ doubled ]) r in
      let sums = store 1 (Ops.add (load (row 3) r) given) in
      let sink = Ops.sink ~kernel:(Ops.kernel_info ~name:"turns" ()) [ sums ] in
      let cells f = Array.init n (fun i -> `Int (Bigint.of_int (f i))) in
      let left =
        Run.on_host
          (Codegen.to_program sink (renderer ()))
          [ (0, cells Fun.id); (3, cells Fun.id) ]
      in
      equal (array Dtypes.value) (cells (( * ) 2)) (List.assoc 0 left);
      equal (array Dtypes.value)
        (cells (fun i -> i + value n i))
        (List.assoc 1 left))

(* The statements of a loop's trip, which run in turn over two cells. *)
type act =
  | Keep  (** Stores the cell's own value. *)
  | Fold  (** Stores what folds to the cell's own value. *)
  | Never  (** Stores where a gate folds to false. *)
  | Triple  (** Stores 3 times the cell, plus the trip, modulo 2^16. *)
  | Add  (** Adds the other cell, modulo 2^16. *)

type statement = {
  act : act;
  cell : int;
  is_gated : bool;  (** Alone at trips whose flag is set. *)
  is_looped : bool;  (** In a loop of its own, of 2 trips. *)
}

type trip = {
  in_registers : bool;  (** The cells, and otherwise in memory. *)
  repeated : bool;  (** In an outer loop, of 2 trips. *)
  statements : statement list;
}

let trip_flags = [| 1; 0; 1 |]
let trip_cells = [| 7; 5 |]
let is_idle s = match s.act with Keep | Fold | Never -> true | _ -> false

let pp_trip ppf t =
  let act = function
    | Keep -> "keep"
    | Fold -> "fold"
    | Never -> "never"
    | Triple -> "triple"
    | Add -> "add"
  in
  let statement s =
    Printf.sprintf "%s %d%s%s" (act s.act) s.cell
      (if s.is_gated then " gated" else "")
      (if s.is_looped then " twice" else "")
  in
  Format.fprintf ppf "%s in %s%s"
    (String.concat ", " (List.map statement t.statements))
    (if t.in_registers then "registers" else "memory")
    (if t.repeated then ", repeated" else "")

let trips =
  let open Gen in
  let statement =
    let+ act =
      frequency
        [
          (1, constant Keep);
          (1, constant Fold);
          (1, constant Never);
          (2, constant Triple);
          (1, constant Add);
        ]
    and+ cell = int_range 0 1
    and+ is_gated = bool
    and+ is_looped = frequency [ (3, constant false); (1, constant true) ] in
    { act; cell; is_gated; is_looped }
  in
  with_pp pp_trip
    (let+ in_registers = bool
     and+ repeated = bool
     and+ statements = list ~size:(int_range 2 4) statement in
     { in_registers; repeated; statements })

let trip_kernel t =
  let int32 = Ops.int ~dtype:Int32 in
  let low x = Ops.alu x And [ int32 0xffff ] in
  let param slot n dt = Shape.param ~shape:[ Int n ] slot dt in
  let read b deps i = Ops.load (Ops.index (Ops.after b deps) [ i ]) [] in
  let loop n id = Ops.range ~dtype:Int32 ~axis_type:Loop (Int n) [ id ] in
  let memory = param 0 2 Int32 and flags = param 1 3 Uint8 in
  let cells, before =
    if not t.in_registers then (memory, [])
    else
      let cells = Shape.placeholder ~slot:9 ~addrspace:Reg [ 2 ] Int32 in
      let start before k =
        let place = Ops.index (Ops.after cells before) [ Ops.int k ] in
        [ Ops.store place (read memory [] (Ops.int k)) ]
      in
      (cells, List.fold_left start [] [ 0; 1 ])
  in
  let j = loop 3 1 in
  let flag = read flags [] j in
  let set = Ops.ne flag (Shape.const_like flag (`Int Bigint.zero))
  and never = Ops.lt flag (Shape.const_like flag (`Int Bigint.zero)) in
  let statement (before, id) s =
    let k = loop 2 id in
    let before = if s.is_looped then k :: before else before in
    let own = read cells before (Ops.int s.cell) in
    let value =
      match s.act with
      | Keep | Never -> own
      | Fold -> Ops.O.((own * int32 1) + int32 0)
      | Triple -> low Ops.O.((own * int32 3) + j)
      | Add ->
          let other = read cells before (Ops.int (1 - s.cell)) in
          low Ops.O.(own + other)
    in
    let value = if s.act = Never then Ops.O.(value + int32 1) else value in
    let place = Ops.int s.cell in
    let place = if s.act = Never then Shape.valid place never else place in
    let place = if s.is_gated then Shape.valid place set else place in
    let st = Ops.store (Ops.index (Ops.after cells before) [ place ]) value in
    ([ (if s.is_looped then Ops.end_ st [ k ] else st) ], id + 1)
  in
  let i = loop 2 0 in
  let around = if t.repeated then [ i ] else [] in
  let last, _ =
    List.fold_left statement ((j :: around) @ before, 2) t.statements
  in
  let ended = List.fold_left (fun st r -> Ops.end_ st [ r ]) in
  let ended = ended (List.hd last) (j :: around) in
  let kept k =
    Ops.store
      (Ops.index (param 2 2 Int32) [ Ops.int k ])
      (read cells [ ended ] (Ops.int k))
  in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"trip" ()) [ kept 0; kept 1 ]

(* What the loops of [t] leave in its cells. *)
let trip_leaves t =
  let cells = Array.copy trip_cells in
  let statement j s =
    for _ = 1 to if s.is_looped then 2 else 1 do
      if (not s.is_gated) || trip_flags.(j) = 1 then
        match s.act with
        | Keep | Fold | Never -> ()
        | Triple -> cells.(s.cell) <- ((3 * cells.(s.cell)) + j) land 0xffff
        | Add -> cells.(s.cell) <- (cells.(0) + cells.(1)) land 0xffff
    done
  in
  for _ = 1 to if t.repeated then 2 else 1 do
    for j = 0 to 2 do
      List.iter (statement j) t.statements
    done
  done;
  cells

let runs_trip renderer t =
  let value v = `Int (Bigint.of_int v) in
  let left =
    Run.on_host
      (Codegen.to_program (trip_kernel t) (renderer ()))
      [
        (0, Array.map value trip_cells);
        (1, Array.map value trip_flags);
        (2, [| value (-1); value (-1) |]);
      ]
  in
  equal (array Dtypes.value)
    (Array.map value (trip_leaves t))
    (List.assoc 2 left)

let statement act = { act; cell = 0; is_gated = false; is_looped = false }

(* A store that writes nothing, before one that changes a cell. *)
let after_idle_stores name renderer =
  let triple = { (statement Triple) with is_gated = true } in
  let trip ?(repeated = false) statements =
    { in_registers = true; repeated; statements }
  in
  cases
    ("a trip's statements after a store that writes nothing run each trip, by "
   ^ name)
    ~id:(Format.asprintf "%a" pp_trip)
    [
      trip [ statement Keep; triple ];
      trip [ statement Fold; triple ];
      trip [ statement Never; triple ];
      trip [ { (statement Keep) with is_looped = true }; triple ];
      trip ~repeated:true [ statement Keep; triple ];
    ]
    (runs_trip renderer)

let trips_run_in_turn name renderer =
  prop ~count:200 ("a trip's statements run in turn, by " ^ name) trips
    (fun t ->
      let rec follows = function
        | s :: (s' :: _ as rest) ->
            (is_idle s && not (is_idle s')) || follows rest
        | _ -> false
      in
      let is_after p =
        match t.statements with
        | first :: next :: _ -> is_idle first && (not (is_idle next)) && p next
        | _ -> false
      in
      cover "a change after a store that writes nothing" (follows t.statements);
      cover "a gated one first of all" (is_after (fun s -> s.is_gated));
      cover "one not gated first of all" (is_after (fun s -> not s.is_gated));
      cover "a loop of a store that writes nothing"
        (List.exists (fun s -> s.is_looped && is_idle s) t.statements);
      cover "cells in memory" (follows t.statements && not t.in_registers);
      runs_trip renderer t)

(* The specification of the lowered graph *)

(* A renderer whose last rewrite makes a node no program holds. *)
let breaking =
  Renderer.v
    ~extra_matcher:
      (Ops.Pattern_matcher.v (fun () ->
           [
             Ops.Pattern_matcher.rule (Ops.Upat.op Call) (fun _ ->
                 Some (Ops.v Source ~arg:(String "x")));
           ]))
    (target "" "" "")

let marker_kernel =
  lazy
    (let marker =
       Ops.call ~inline:true
         (Ops.native ~returns:(Ops.Scalar Int32) (Ops.Format "make_movement()"))
         []
     in
     Ops.sink ~kernel:(Ops.kernel_info ())
       [
         Ops.store
           (Ops.index (Shape.param ~shape:[ Int 1 ] 0 Int32) [ Ops.int 0 ])
           marker;
       ])

let checks_what_it_lowers () =
  Setting.context
    [ B (Setting.spec, 1) ]
    (fun () ->
      raises_match (Exn.invalid_arg ~sub:"UOp verification failed") (fun () ->
          Codegen.full_rewrite_to_sink ~optimize:false
            (Lazy.force marker_kernel) breaking))

(* Tensor cores on CUDA

   [c = cast dt (Σ_r float32 a.(i, r) * float32 b.(r, j) + 0)] for an [m] by [k]
   matrix [a] and a [k] by [n] matrix [b] of [dt], row-major: a product of
   16-bit floats summed in float32 from its initial value, as rune lowers a
   contraction. On CUDA a tensor core of [dt] computes it in tiles of 16 by 16
   by 16; a product of one tile sums in one step of the core. *)

let widened_product ?opts_to_apply ?(out = fun dt -> dt) dt (m, k, n) =
  let c = Shape.param ~shape:[ Ops.Int (m * n) ] 0 (out dt)
  and a = Shape.param ~shape:[ Ops.Int (m * k) ] 1 dt
  and b = Shape.param ~shape:[ Ops.Int (k * n) ] 2 dt in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and r = Ops.range ~axis_type:Weak (Int k) [ 2 ] in
  let at x idx = Ops.cast (Ops.index x [ idx ]) Float32 in
  let sum =
    Ops.reduce (at a ((i * int k) + r) * at b ((r * int n) + j)) Add [ r ]
  in
  let store =
    Ops.store
      (Ops.index c [ (i * int n) + j ])
      (Ops.cast (sum + float 0.) (out dt))
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ?opts_to_apply ())
    [ Ops.end_ store [ i; j ] ]

(* CUDA's first GPU and its renderer, skipping without them. *)
let on_cuda () =
  let d = Gpus.gpu "CUDA" in
  (d, Tolk_engine.renderer d)

(* CUDA's first GPU and the renderer of its C, skipping without them. *)
let cuda_in_c () = Gpus.in_c "CUDA"

(* CUDA's first GPU and the renderer [renderer] for it, skipping without them:
   ["CUDA"] writes C, which NVRTC compiles, and ["NVIDIA"] instructions. *)
let cuda_renderers = [ "CUDA"; "NVIDIA" ]

let on_cuda_by renderer =
  let d, _ = on_cuda () in
  match Device.renderer { (Tolk_engine.target d) with renderer } with
  | r -> (d, r)
  | exception Failure why -> skip ~reason:why ()

let compiled_for r k =
  match Codegen.to_program k r with
  | prg -> prg
  | exception Renderer.Compiler.Compile_error m
    when String.includes ~affix:"cannot open source file" m ->
      skip ~reason:("a header is missing, set CUDA_PATH: " ^ m) ()

(* Integers from -2 to 2: each product and every sum of at most 64 of them is
   exact in float32, and each sum, at most 256 in magnitude, in [dt]. *)
let small_integers seed size =
  let st = Random.State.make [| seed |] in
  Array.init size (fun _ -> Random.State.int st 5 - 2)

(* A tensor core, asked for, so that the core is what runs whatever the
   hand-coded optimisations would choose. *)
let core = [ Opt.Tc { axis = 0; tc_select = -1; tc_opt = 0; use_tc = 1 } ]

let product_on_cuda ?opts_to_apply (dt, (tm, tk, tn), seed) =
  let d, r = cuda_in_c () in
  let m, k, n = (16 * tm, 16 * tk, 16 * tn) in
  let a = small_integers seed (m * k)
  and b = small_integers (seed + 1) (k * n) in
  let exact =
    Array.init (m * n) (fun e ->
        let i = e / n and j = e mod n in
        let s = ref 0 in
        for q = 0 to k - 1 do
          s := !s + (a.((i * k) + q) * b.((q * n) + j))
        done;
        `Float (Float.of_int !s))
  in
  let values x = Array.map (fun v -> `Float (Float.of_int v)) x in
  let prg = compiled_for r (widened_product ?opts_to_apply dt (m, k, n)) in
  let wmmas = List.filter (is Wmma) (Ops.src (Ops.nth prg 1)) in
  less ~msg:"tensor cores" int ~than:(List.length wmmas) 0;
  equal (array Dtypes.value) exact
    (List.assoc 0 (Run.on d prg [ (1, values a); (2, values b) ]))

let covered ((_, (tm, tk, tn), _) as c) =
  cover "one tile" (tm = 1 && tk = 1 && tn = 1);
  cover "a sum of one tile" (tk = 1);
  product_on_cuda ~opts_to_apply:core c

let tiles =
  let count = Gen.int_range 1 4 in
  Gen.frequency
    [ (1, Gen.constant (1, 1, 1)); (2, Gen.triple count count count) ]

let products_gen =
  Gen.with_pp
    (fun ppf (dt, (tm, tk, tn), seed) ->
      Format.fprintf ppf "%a [%d; %d] by [%d; %d], seed %d" Dtype.pp dt
        (16 * tm) (16 * tk) (16 * tk) (16 * tn) seed)
    (Gen.triple
       (Gen.of_list [ Dtype.Float16; Dtype.Bfloat16 ])
       tiles
       (Gen.int_range 0 1_000_000))

(* [c = a + b] over 64 bfloat16s, each thread adding [lanes] of them: a GPU
   loads and stores the lanes of a thread as one vector. *)
let bfloat16_sum lanes =
  let n = 64 in
  let c = Shape.param ~shape:[ Ops.Int n ] 0 Bfloat16
  and a = Shape.param ~shape:[ Ops.Int n ] 1 Bfloat16
  and b = Shape.param ~shape:[ Ops.Int n ] 2 Bfloat16 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let at x = Ops.index x [ i ] in
  let opts_to_apply =
    [ Opt.Split { axis = 0; amount = lanes; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (at c) Ops.O.(at a + at b)) [ i ] ]

let sum_on_cuda lanes =
  let d, r = on_cuda () in
  let a = small_integers 1 64 and b = small_integers 2 64 in
  let values x = Array.map (fun v -> `Float (Float.of_int v)) x in
  let exact = Array.map2 (fun x y -> `Float (Float.of_int (x + y))) a b in
  let prg = compiled_for r (bfloat16_sum lanes) in
  equal (array Dtypes.value) exact
    (List.assoc 0 (Run.on d prg [ (1, values a); (2, values b) ]))

let bfloat16_vectors_on_cuda =
  group "bfloat16 vectors on CUDA"
    [
      cases "a bfloat16 sum of lanes loaded and stored together is exact"
        ~id:(Printf.sprintf "%d lanes")
        [ 2; 4 ] sum_on_cuda;
    ]

(* [s[i] = Σ_l (x[i, l] - max_k x[i, k])] over [rows] rows of [n] float32: the
   sum reads the maximum. A group of 32 threads of the maximum's axis splits the
   sum's by the same threads. *)
let shifted_sums rows n =
  let s = Shape.param ~shape:[ Ops.Int rows ] 0 Float32
  and x = Shape.param ~shape:[ Ops.Int (rows * n) ] 1 Float32 in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ]
  and k = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and l = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let open Ops.O in
  let at r = Ops.load (Ops.index x [ (i * int n) + r ]) [] in
  let m = Ops.reduce (at k) Max [ k ] in
  let opts_to_apply =
    [ Opt.Split { axis = 1; amount = 32; target = Local; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [
      Ops.end_
        (Ops.store (Ops.index s [ i ]) (Ops.reduce (at l - m) Add [ l ]))
        [ i ];
    ]

let grouped_dependent_on_cuda () =
  let d, r = cuda_in_c () in
  let rows = 4 and n = 256 in
  let x = small_integers 3 (rows * n) in
  let row i = Array.sub x (i * n) n in
  (* Sums of at most 256 integers of magnitude at most 4 are exact. *)
  let exact =
    Array.init rows (fun i ->
        let m = Array.fold_left max min_int (row i) in
        `Float (Float.of_int (Array.fold_left (fun s v -> s + v - m) 0 (row i))))
  in
  let prg = compiled_for r (shifted_sums rows n) in
  let locals =
    List.filter
      (fun u -> is Buffer u && in_space Local u)
      (Ops.src (Ops.nth prg 1))
  in
  equal ~msg:"a shared buffer for each reduction" int 2 (List.length locals);
  equal (array Dtypes.value) exact
    (List.assoc 0
       (Run.on d prg [ (1, Array.map (fun v -> `Float (Float.of_int v)) x) ]))

let grouped_on_cuda =
  group "groups on CUDA"
    [
      test "a sum that reads a maximum shares the maximum's group, exactly"
        grouped_dependent_on_cuda;
    ]

(* CUDA's renderer of the older GPU [arch], and the first GPU, which runs its
   kernels: NVRTC compiles their source to PTX of [arch], which the driver
   compiles for the GPU. *)
let older_cuda arch =
  let d, _ = on_cuda () in
  match Compiler_cuda.nvrtc ~ptx:true arch with
  | compiler -> (d, renderer_for ~compiler (target "CUDA" "CUDA" arch))
  | exception Failure why -> skip ~reason:why ()

(* [c = a] over [n] elements of [dt], every code by default, each thread copying
   [lanes] of them: a GPU that emulates [dt] moves a thread's lanes as one
   vector of its storage. *)
let copy_of_codes ?(n = 0) dt lanes =
  let n = if n > 0 then n else 1 lsl Dtype.bitsize dt in
  let c = Shape.param ~shape:[ Ops.Int n ] 0 dt
  and a = Shape.param ~shape:[ Ops.Int n ] 1 dt in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let opts_to_apply =
    [ Opt.Split { axis = 0; amount = lanes; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (Ops.index c [ i ]) (Ops.index a [ i ])) [ i ] ]

(* The program's buffers hold the emulated float's storage: its codes, as
   unsigned integers of its width. *)
let code = function
  | `Int z -> Bigint.to_int z
  | _ -> invalid_arg "a code is an integer"

let copies_codes (dt, arch, lanes) =
  let d, r = older_cuda arch in
  let codes = List.init (1 lsl Dtype.bitsize dt) Fun.id in
  let prg = compiled_for r (copy_of_codes dt lanes) in
  let vectors =
    List.filter
      (fun u -> is Load u && Shape.max_numel u = lanes)
      (Ops.src (Ops.nth prg 1))
  in
  less ~msg:"loads of all lanes" int ~than:(List.length vectors) 0;
  let stored = List.map (fun c -> `Int (Bigint.of_int c)) codes in
  let out = Run.on d prg [ (1, Array.of_list stored) ] in
  equal (list int) codes (Array.to_list (Array.map code (List.assoc 0 out)))

let emulated_vectors_on_cuda =
  group "emulated floats' vectors on CUDA"
    [
      cases "a copy of every code, a thread's lanes moved together, keeps it"
        ~id:(fun (dt, arch, lanes) ->
          Format.asprintf "%a on %s, %d lanes" Dtype.pp dt arch lanes)
        Dtype.
          [
            (Bfloat16, "sm_75", 2);
            (Bfloat16, "sm_75", 4);
            (Fp8e4m3, "sm_80", 2);
            (Fp8e4m3, "sm_80", 4);
            (Fp8e4m3fnuz, "sm_89", 4);
          ]
        copies_codes;
      test "writes an sm_75 copy of bfloat16 lanes with its vector declared"
        (fun () ->
          let r = renderer_for (target "CUDA" "CUDA" "sm_75") in
          let prg = Codegen.to_program (copy_of_codes ~n:8 Bfloat16 4) r in
          expect (source prg)
          @@ __POS_OF__
               {|
            typedef unsigned int uint;
            #define INFINITY (__int_as_float(0x7f800000))
            #define NAN (__int_as_float(0x7fffffff))
            template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
            struct __align__(8) unsigned_short4 { unsigned short x, y, z, w; }; __device__ unsigned_short4 make_unsigned_short4(unsigned short x, unsigned short y, unsigned short z, unsigned short w) { unsigned_short4 r={x, y, z, w}; return r; }
            extern "C" __global__ void __launch_bounds__(1) E_2_4(unsigned short* data0_8, unsigned short* data1_8) {
              int gidx0 = blockIdx.x; /* 2 */
              int alu0 = (gidx0<<2);
              unsigned_short4 val0 = (*((unsigned_short4*)((data1_8+alu0))));
              *((unsigned_short4*)((data0_8+alu0))) = val0;
            }
            |});
    ]

(* Byte assemblies on CUDA

   [c.(i)], over 64 values, an int32 assembled by one of the forms below from
   [lo = a.(2 i + 1 + off)] and [hi = a.(2 i + off)], each thread assembling
   two: bytes in descending addresses, which LLVM's load combine folds into a
   byte-swapped load at the address of the first byte's vector, the wrong one
   where that byte is not its vector's first. Merged, a thread's four bytes are
   one word, [hi] of its second value at the word's byte 2. *)

let assemblies = [ "or"; "masked or"; "masked add"; "xor"; "times 256" ]

let assembly dt form off =
  let n = 64 in
  let c = Shape.param ~shape:[ Ops.Int n ] 0 Int32
  and a = Shape.param ~shape:[ Ops.Int ((2 * n) + 4) ] 1 dt in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let byte o = Ops.cast (Ops.index a [ Ops.O.((i * int 2) + int o) ]) Int32 in
  let k v = Ops.int ~dtype:Int32 v in
  let lo = byte (off + 1) and hi = byte off in
  let mask x = Ops.bitwise_and x (k 255) in
  let w =
    match form with
    | "or" -> Ops.bitwise_or lo (Ops.shl hi (k 8))
    | "masked or" -> Ops.bitwise_or (mask lo) (Ops.shl (mask hi) (k 8))
    | "masked add" -> Ops.add (mask lo) (Ops.shl (mask hi) (k 8))
    | "xor" -> Ops.bitwise_xor lo (Ops.shl hi (k 8))
    | _ -> Ops.add lo (Ops.mul hi (k 256))
  in
  let opts_to_apply =
    [ Opt.Split { axis = 0; amount = 2; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (Ops.index c [ i ]) w) [ i ] ]

(* 132 bytes of [dt], half of them with the top bit set: an or of a sign
   extended [lo] sets the bits above it. *)
let assembled_bytes dt =
  let signed = Dtype.equal dt Dtype.Int8 in
  Array.init 132 (fun j ->
      let v = ((j * 37) + 11) mod 256 in
      if signed && v > 127 then v - 256 else v)

let assembles (dt, form, off) =
  let d, r = cuda_in_c () in
  let a = assembled_bytes dt in
  let exact =
    Array.init 64 (fun i ->
        let lo = a.((2 * i) + 1 + off) and hi = a.((2 * i) + off) in
        let v =
          match form with
          | "or" -> lo lor (hi lsl 8)
          | "masked or" -> lo land 255 lor ((hi land 255) lsl 8)
          | "masked add" -> (lo land 255) + ((hi land 255) lsl 8)
          | "xor" -> lo lxor (hi lsl 8)
          | _ -> lo + (hi * 256)
        in
        `Int (Bigint.of_int v))
  in
  let prg = compiled_for r (assembly dt form off) in
  let words =
    List.filter
      (fun u -> is Load u && Shape.max_numel u = 4)
      (Ops.src (Ops.nth prg 1))
  in
  (* A thread's four bytes from a word's boundary are one load of the word. *)
  if Dtype.equal dt Dtype.Uint8 && off = 0 then
    equal ~msg:"loads of a word" int 1 (List.length words);
  let stored = Array.map (fun v -> `Int (Bigint.of_int v)) a in
  equal (array Dtypes.value) exact (List.assoc 0 (Run.on d prg [ (1, stored) ]))

(* Words of bytes on CUDA

   [c.(i) = int32 a.(stride i)] over 64 values, each thread loading four, from a
   buffer [a] whose first byte lies [phase] bytes past a 16-byte boundary: the
   loads merge into words only where their bytes start on a word's or a half's
   boundary, and a merge that ignored the phase would read the wrong bytes or
   fault. Stride 0 is a broadcast, every thread reading [a.(0)]. *)
let word_copy ~phase ~stride =
  let n = 64 in
  let c = Shape.param ~shape:[ Ops.Int n ] 0 Int32
  and a =
    Shape.param
      ~shape:[ Ops.Int ((max 1 stride * n) + 4) ]
      ~phase ~align:16 1 Uint8
  in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let v = Ops.cast (Ops.index a [ Ops.O.(i * int stride) ]) Int32 in
  let opts_to_apply =
    [ Opt.Split { axis = 0; amount = 4; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (Ops.index c [ i ]) v) [ i ] ]

(* The widths of [prg]'s loads of more than one lane. *)
let merged_loads prg =
  List.filter_map
    (fun u ->
      if is Load u && Shape.max_numel u > 1 then Some (Shape.max_numel u)
      else None)
    (Ops.src (Ops.nth prg 1))

let byte_values n = Array.init n (fun j -> ((j * 37) + 11) mod 256)

let copies_words (phase, stride) =
  let d, r = cuda_in_c () in
  let a = byte_values ((max 1 stride * 64) + 4) in
  let prg = compiled_for r (word_copy ~phase ~stride) in
  (* A thread's bytes [4 t + phase .. 4 t + phase + 3] from the boundary: one
     word at phase 0, two halves at 2, the one aligned half at 1 and 3; lanes
     apart merge nothing. *)
  let widths =
    match (stride, phase) with
    | 1, 0 -> [ 4 ]
    | 1, 2 -> [ 2; 2 ]
    | 1, _ -> [ 2 ]
    | _ -> []
  in
  equal ~msg:"merged loads" (slist int compare) widths (merged_loads prg);
  let exact = Array.init 64 (fun i -> `Int (Bigint.of_int a.(stride * i))) in
  let stored = Array.map (fun v -> `Int (Bigint.of_int v)) a in
  equal (array Dtypes.value) exact (List.assoc 0 (Run.on d prg [ (1, stored) ]))

(* [c.(i) = uint8 a.(i)] over 64 values, each thread storing four, into a buffer
   [c] whose first byte lies [phase] bytes past a 16-byte boundary: the stores
   merge into words only where their bytes start on a word's or a half's
   boundary, and a merge that ignored the phase would write the wrong bytes or
   fault. *)
let word_store ~phase =
  let n = 64 in
  let c = Shape.param ~shape:[ Ops.Int n ] ~phase ~align:16 0 Uint8
  and a = Shape.param ~shape:[ Ops.Int n ] 1 Int32 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let v = Ops.cast (Ops.index a [ i ]) Uint8 in
  let opts_to_apply =
    [ Opt.Split { axis = 0; amount = 4; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (Ops.index c [ i ]) v) [ i ] ]

let stores_words phase =
  let d, r = cuda_in_c () in
  let a = byte_values 64 in
  let prg = compiled_for r (word_store ~phase) in
  let merged =
    List.filter_map
      (fun u ->
        if not (is Store u) then None
        else
          let n = Shape.max_numel (Ops.nth u 1) in
          if n > 1 then Some n else None)
      (Ops.src (Ops.nth prg 1))
  in
  (* As the loads of {!copies_words}: one word at phase 0, two halves at 2, the
     one aligned half at 1 and 3. *)
  let widths = match phase with 0 -> [ 4 ] | 2 -> [ 2; 2 ] | _ -> [ 2 ] in
  equal ~msg:"merged stores" (slist int compare) widths merged;
  let values = Array.map (fun v -> `Int (Bigint.of_int v)) a in
  equal (array Dtypes.value) values
    (List.assoc 0 (Run.on d prg [ (1, values) ]))

(* [c.(i) = uint8 a.(i)] stored where [i < 40] alone, each thread storing four:
   a gated word, written by the threads whose gate holds. *)
let gated_store =
  let n = 64 in
  let c = Shape.param ~shape:[ Ops.Int n ] 0 Uint8
  and a = Shape.param ~shape:[ Ops.Int n ] 1 Int32 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let at = Ops.where Ops.O.(i < int 40) i (Shape.const_like i `Invalid) in
  let v = Ops.cast (Ops.index a [ i ]) Uint8 in
  let opts_to_apply =
    [ Opt.Split { axis = 0; amount = 4; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (Ops.index c [ at ]) v) [ i ] ]

(* [c.(i) = a.(63 - i)] over 64 bytes, each thread storing four, from a buffer
   [a] whose first byte lies [phase] bytes past a 16-byte boundary: each word
   stored is built from bytes read in descending addresses, the pattern a
   compiler's load combine may fold. *)
let reversed_bytes ~phase =
  let n = 64 in
  let c = Shape.param ~shape:[ Ops.Int n ] 0 Uint8
  and a = Shape.param ~shape:[ Ops.Int (n + 4) ] ~phase ~align:16 1 Uint8 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let last = n - 1 in
  let v = Ops.index a [ Ops.O.(int last - i) ] in
  let opts_to_apply =
    [ Opt.Split { axis = 0; amount = 4; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (Ops.index c [ i ]) v) [ i ] ]

let reverses_bytes phase =
  let d, r = on_cuda () in
  let a = byte_values 68 in
  let prg = compiled_for r (reversed_bytes ~phase) in
  let values = Array.map (fun v -> `Int (Bigint.of_int v)) a in
  equal (array Dtypes.value)
    (Array.init 64 (fun i -> values.(63 - i)))
    (List.assoc 0 (Run.on d prg [ (1, values) ]))

(* [c.(i) = int32 a.(i)] where [i < 40], else [0], each thread loading four: a
   gated load of a word, whose alternative is a word of zeros built from its
   lanes. *)
let gated_word =
  let n = 64 in
  let c = Shape.param ~shape:[ Ops.Int n ] 0 Int32
  and a = Shape.param ~shape:[ Ops.Int n ] 1 Uint8 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let at = Ops.where Ops.O.(i < int 40) i (Shape.const_like i `Invalid) in
  let v = Ops.cast (Ops.index a [ at ]) Int32 in
  let opts_to_apply =
    [ Opt.Split { axis = 0; amount = 4; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (Ops.index c [ i ]) v) [ i ] ]

(* [c.(i) = where (s.(i) <> 0) a.(i) b.(i)] over 64 8-bit floats, each thread
   selecting four: on a GPU that emulates the float the selected lanes are
   stored together, as a word of bytes built from them. *)
let selected_codes dt =
  let n = 64 in
  let c = Shape.param ~shape:[ Ops.Int n ] 0 dt
  and a = Shape.param ~shape:[ Ops.Int n ] 1 dt
  and b = Shape.param ~shape:[ Ops.Int n ] 2 dt
  and sel = Shape.param ~shape:[ Ops.Int n ] 3 Int32 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let at x = Ops.index x [ i ] in
  let v = Ops.where Ops.O.(at sel <> Ops.int ~dtype:Int32 0) (at a) (at b) in
  let opts_to_apply =
    [ Opt.Split { axis = 0; amount = 4; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (at c) v) [ i ] ]

(* The selection of 64 codes of [dt], every lane's choice from [sel], on the GPU
   through CUDA's renderer of [arch]: each output's code is its lane's choice,
   bit for bit. *)
let selects_codes (dt, arch) =
  let d, r = if arch = "sm_89" then cuda_in_c () else older_cuda arch in
  let x = Array.init 64 (fun j -> ((j * 37) + 11) mod 256)
  and y = Array.init 64 (fun j -> ((j * 101) + 3) mod 256)
  and sel = Array.init 64 (fun j -> j * 7 mod 3) in
  let prg = compiled_for r (selected_codes dt) in
  let words =
    List.filter
      (fun u -> is Store u && Shape.max_numel (Ops.nth u 1) = 4)
      (Ops.src (Ops.nth prg 1))
  in
  equal ~msg:"stores of a word" int 1 (List.length words);
  let codes a = Array.map (fun v -> `Int (Bigint.of_int v)) a in
  let out =
    Run.on d prg
      [
        (1, codes x);
        (2, codes y);
        (3, Array.map (fun v -> `Int (Bigint.of_int v)) sel);
      ]
  in
  equal (list int)
    (List.init 64 (fun j -> if sel.(j) <> 0 then x.(j) else y.(j)))
    (Array.to_list (Array.map code (List.assoc 0 out)))

let words_on_cuda =
  group "words of bytes on CUDA"
    [
      cases "bytes copied from any start, stride and phase keep their values"
        ~id:(fun (phase, stride) ->
          Printf.sprintf "phase %d, stride %d" phase stride)
        (List.concat_map
           (fun stride -> List.map (fun p -> (p, stride)) [ 0; 1; 2; 3 ])
           [ 1; 2; 0 ])
        copies_words;
      cases "bytes stored at any phase keep their values"
        ~id:(Printf.sprintf "phase %d")
        [ 0; 1; 2; 3 ] stores_words;
      test "a gated word of bytes is stored where the gate holds" (fun () ->
          let d, r = cuda_in_c () in
          let a = byte_values 64 in
          let prg = compiled_for r gated_store in
          let words =
            List.filter
              (fun u -> is Store u && Shape.max_numel (Ops.nth u 1) = 4)
              (Ops.src (Ops.nth prg 1))
          in
          equal ~msg:"stores of a word" int 1 (List.length words);
          let values = Array.map (fun v -> `Int (Bigint.of_int v)) a in
          equal (array Dtypes.value)
            (Array.init 64 (fun i ->
                 if i < 40 then values.(i) else `Int Bigint.zero))
            (List.assoc 0 (Run.on d prg [ (1, values) ])));
      cases "words of bytes read in descending addresses keep their values"
        ~id:(Printf.sprintf "phase %d")
        [ 0; 1; 2; 3 ] reverses_bytes;
      test "a gated word reads its bytes where the gate holds, zeros elsewhere"
        (fun () ->
          let d, r = cuda_in_c () in
          let a = byte_values 64 in
          let prg = compiled_for r gated_word in
          equal ~msg:"merged loads" (list int) [ 4 ] (merged_loads prg);
          let exact =
            Array.init 64 (fun i ->
                `Int (Bigint.of_int (if i < 40 then a.(i) else 0)))
          in
          let stored = Array.map (fun v -> `Int (Bigint.of_int v)) a in
          equal (array Dtypes.value) exact
            (List.assoc 0 (Run.on d prg [ (1, stored) ])));
      test "writes a gated word's alternative as a word of zero bytes"
        (fun () ->
          expect (source (Codegen.to_program gated_word sm_89))
          @@ __POS_OF__
               {|
            typedef unsigned int uint;
            #define INFINITY (__int_as_float(0x7f800000))
            #define NAN (__int_as_float(0x7fffffff))
            template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
            extern "C" __global__ void __launch_bounds__(1) E_16_4(int* data0_64, unsigned char* data1_64) {
              int gidx0 = blockIdx.x; /* 16 */
              int alu0 = (gidx0<<2);
              uint val0 = ((gidx0<10)?*((uint*)((data1_64+alu0))):((uint)((((uint)(((unsigned char)(0u))))<<0u)|(((uint)(((unsigned char)(0u))))<<8u)|(((uint)(((unsigned char)(0u))))<<16u)|(((uint)(((unsigned char)(0u))))<<24u))));
              *((int4*)((data0_64+alu0))) = make_int4(((int)(((unsigned char)(val0>>0u)))),((int)(((unsigned char)(val0>>8u)))),((int)(((unsigned char)(val0>>16u)))),((int)(((unsigned char)(val0>>24u)))));
            }
            |});
      cases
        "an emulated float's selected lanes, stored as a word, keep each code"
        ~id:(fun (dt, arch) -> Format.asprintf "%a on %s" Dtype.pp dt arch)
        Dtype.[ (Fp8e4m3, "sm_80"); (Fp8e4m3fnuz, "sm_89") ]
        selects_codes;
      test "writes an sm_80 store of selected 8-bit floats as a word" (fun () ->
          let r = renderer_for (target "CUDA" "CUDA" "sm_80") in
          let prg = Codegen.to_program (selected_codes Dtype.Fp8e4m3) r in
          expect (source prg)
          @@ __POS_OF__
               {|
            typedef unsigned int uint;
            #define INFINITY (__int_as_float(0x7f800000))
            #define NAN (__int_as_float(0x7fffffff))
            template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
            extern "C" __global__ void __launch_bounds__(1) E_16_4(unsigned char* data0_64, unsigned char* data1_64, unsigned char* data2_64, int* data3_64) {
              int gidx0 = blockIdx.x; /* 16 */
              int alu0 = (gidx0<<2);
              uint val0 = (*((uint*)((data1_64+alu0))));
              uint val1 = (*((uint*)((data2_64+alu0))));
              int4 val2 = (*((int4*)((data3_64+alu0))));
              unsigned char alu1 = ((val2.x==0)?((unsigned char)(val1>>0u)):((unsigned char)(val0>>0u)));
              unsigned char alu2 = ((val2.y==0)?((unsigned char)(val1>>8u)):((unsigned char)(val0>>8u)));
              unsigned char alu3 = ((val2.z==0)?((unsigned char)(val1>>16u)):((unsigned char)(val0>>16u)));
              unsigned char alu4 = ((val2.w==0)?((unsigned char)(val1>>24u)):((unsigned char)(val0>>24u)));
              *((uint*)((data0_64+alu0))) = ((uint)((((uint)(alu1))<<0u)|(((uint)(alu2))<<8u)|(((uint)(alu3))<<16u)|(((uint)(alu4))<<24u)));
            }
            |});
    ]

let byte_assemblies_on_cuda =
  group "byte assemblies on CUDA"
    [
      cases "an int32 assembled from bytes in descending addresses is exact"
        ~id:(fun (dt, form, off) ->
          Format.asprintf "%a, %s, from byte %d" Dtype.pp dt form off)
        (List.concat_map
           (fun dt ->
             List.concat_map
               (fun form ->
                 List.map (fun off -> (dt, form, off)) [ 0; 1; 2; 3 ])
               assemblies)
           Dtype.[ Uint8; Int8 ])
        assembles;
      test "writes a thread's four bytes as a word read by shifts" (fun () ->
          let prg = Codegen.to_program (assembly Dtype.Uint8 "or" 0) sm_89 in
          expect (source prg)
          @@ __POS_OF__
               {|
            typedef unsigned int uint;
            #define INFINITY (__int_as_float(0x7f800000))
            #define NAN (__int_as_float(0x7fffffff))
            template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
            extern "C" __global__ void __launch_bounds__(1) E_32_2(int* data0_64, unsigned char* data1_132) {
              int gidx0 = blockIdx.x; /* 32 */
              uint val0 = (*((uint*)((data1_132+(gidx0<<2)))));
              *((int2*)((data0_64+(gidx0<<1)))) = make_int2((((int)(((unsigned char)(val0>>8u))))|(((int)(((unsigned char)(val0>>0u))))<<8)),(((int)(((unsigned char)(val0>>24u))))|(((int)(((unsigned char)(val0>>16u))))<<8)));
            }
            |});
    ]

(* [c = Σ_r a.(i, r) * float32 b.(r, j)] for a float32 [a] and a bfloat16 [b],
   as attention's values multiply float32 weights by bfloat16 values: a bfloat16
   core would round [a], which the program does not round, so no core takes
   it. *)
let mixed_product (m, k, n) =
  let c = Shape.param ~shape:[ Ops.Int (m * n) ] 0 Float32
  and a = Shape.param ~shape:[ Ops.Int (m * k) ] 1 Float32
  and b = Shape.param ~shape:[ Ops.Int (k * n) ] 2 Bfloat16 in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and r = Ops.range ~axis_type:Weak (Int k) [ 2 ] in
  let x = Ops.index a [ (i * int k) + r ]
  and y = Ops.cast (Ops.index b [ (r * int n) + j ]) Float32 in
  let sum = Ops.reduce (x * y) Add [ r ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index c [ (i * int n) + j ]) sum) [ i; j ] ]

let mixed_on_cuda (m, k, n) =
  let d, r = on_cuda () in
  let a = small_integers 3 (m * k) and b = small_integers 4 (k * n) in
  let exact =
    Array.init (m * n) (fun e ->
        let i = e / n and j = e mod n in
        let s = ref 0 in
        for q = 0 to k - 1 do
          s := !s + (a.((i * k) + q) * b.((q * n) + j))
        done;
        `Float (Float.of_int !s))
  in
  let values x = Array.map (fun v -> `Float (Float.of_int v)) x in
  let prg = compiled_for r (mixed_product (m, k, n)) in
  let wmmas = List.filter (is Wmma) (Ops.src (Ops.nth prg 1)) in
  equal ~msg:"tensor cores" int 0 (List.length wmmas);
  equal (array Dtypes.value) exact
    (List.assoc 0 (Run.on d prg [ (1, values a); (2, values b) ]))

(* [core] and an unroll by 2 of the K axis it leaves, which sums two steps of
   the core in each trip of the loop. *)
let unrolled ast r =
  let s = Postrange.Scheduler.v ast r in
  match Postrange.Scheduler.apply_opt s (List.hd core) with
  | Ok [ _; _; k ] ->
      let axis =
        Option.get (List.find_index (( == ) k) (Postrange.Scheduler.rngs s))
      in
      core @ [ Opt.Split { axis; amount = 2; target = Upcast; top = false } ]
  | _ -> failwith "no tensor core"

(* Tensor-core accumulators

   A sum of tensor cores starts each core from a zero accumulator, which the
   running sum replaces: no loop adds [+0.] to it. The rule is codegen's, so a
   renderer that has only a target's tensor cores, and no compiler, states it on
   any machine. *)

let tensor_core_targets =
  [
    ("Metal", target "METAL" "METAL" "Apple9", Tc.metal);
    ("CUDA sm_75", target "CUDA" "CUDA" "sm_75", Tc.cuda_sm75);
    ("CUDA sm_80", target "CUDA" "CUDA" "sm_80", Tc.cuda_sm80);
    ("RDNA 3", target "AMD" "HIP" "gfx1100", Tc.amd_rdna3);
    ("RDNA 4", target "AMD" "HIP" "gfx1201", Tc.amd_rdna4);
    ("CDNA 3", target "AMD" "HIP" "gfx942", Tc.amd_cdna3);
    ("CDNA 4", target "AMD" "HIP" "gfx950", Tc.amd_cdna4);
  ]

(* The float constants and additions an accumulator is computed from, short of
   storage read after other nodes ([After]), which holds neither, and of other
   cores, each looked at on its own. *)
let zero_terms acc =
  let enter u = not (is After u || is Wmma u) in
  List.filter
    (fun u -> Dtype.is_float (Ops.dtype u) && (is Const u || is Add u))
    (Ops.toposort ~gate:enter ~calls:Enter acc)

(* A float16 product of 32 by 128 by 32 summed in float32 from its tensor cores,
   [steps] steps of K a trip (1 or 2), in a loop of two trips or more. *)
let replaces_a_zero ((_, t, cores), steps) =
  let r = Renderer.v ~tensor_cores:cores t in
  let shape = (32, 128, 32) in
  let opts_to_apply =
    if steps = 2 then unrolled (widened_product Float16 shape) r else core
  in
  let k = widened_product ~opts_to_apply Float16 shape in
  let wmmas =
    List.filter (is Wmma)
      (Ops.toposort ~calls:Enter (Codegen.full_rewrite_to_sink k r))
  in
  greater ~msg:"tensor cores" int ~than:0 (List.length wmmas);
  List.iter (fun w -> equal (list Uops.uop) [] (zero_terms (Ops.nth w 2))) wmmas

let accumulators =
  group "tensor-core accumulators"
    [
      cases "the running sum replaces a zero accumulator"
        ~id:(fun ((name, _, _), steps) ->
          Printf.sprintf "%s, %d steps a trip" name steps)
        (List.concat_map (fun t -> [ (t, 1); (t, 2) ]) tensor_core_targets)
        replaces_a_zero;
    ]

(* Floats of magnitudes from [2^-8] to [2^8]: the sums of their products round,
   so that a sum's order shows in its bits. *)
let fractions seed size =
  let st = Random.State.make [| seed |] in
  Array.init size (fun _ ->
      let f = Float.of_int (Random.State.int st 2048 - 1024) /. 1024. in
      `Float (Float.ldexp f (Random.State.int st 17 - 8)))

let sum_bits (dt, tk, seed) =
  let d, r = on_cuda () in
  let m, k, n = (32, 32 * tk, 32) in
  let a = fractions seed (m * k) and b = fractions (seed + 1) (k * n) in
  let run opts_to_apply =
    let ast = widened_product ~opts_to_apply ~out:(fun _ -> Float32) dt in
    let prg = compiled_for r (ast (m, k, n)) in
    List.assoc 0 (Run.on d prg [ (1, a); (2, b) ])
  in
  cover "the K axis unrolled into one step" (tk = 1);
  cover "a loop of unrolled steps" (tk > 1);
  let opts = unrolled (widened_product dt (m, k, n)) r in
  equal (array Dtypes.value) (run core) (run opts)

let sums_gen =
  Gen.with_pp
    (fun ppf (dt, tk, seed) ->
      Format.fprintf ppf "%a K = %d, seed %d" Dtype.pp dt (32 * tk) seed)
    (Gen.triple
       (Gen.of_list [ Dtype.Float16; Dtype.Bfloat16 ])
       (Gen.int_range 1 4)
       (Gen.int_range 0 1_000_000))

(* A 3 by 3 convolution of [c] channels into [o], over a [w + 2] square input
   padded by hand: its window reads [y + ky] and [x + kx], so it reduces over
   three axes, a core taking one. The optimisations are the hand-coded rules'
   for [r]. *)
let conv_kernel ?opts_to_apply dt (c, o, w) =
  let p = w + 2 in
  let out = Shape.param ~shape:[ Ops.Int (o * w * w) ] 0 Float32
  and x = Shape.param ~shape:[ Ops.Int (c * p * p) ] 1 dt
  and f = Shape.param ~shape:[ Ops.Int (o * c * 9) ] 2 dt in
  let pp = p * p and ww = w * w and c9 = c * 9 in
  let open Ops.O in
  let oc = Ops.range ~axis_type:Weak (Int o) [ 0 ]
  and y = Ops.range ~axis_type:Weak (Int w) [ 1 ]
  and xx = Ops.range ~axis_type:Weak (Int w) [ 2 ]
  and ci = Ops.range ~axis_type:Weak (Int c) [ 3 ]
  and ky = Ops.range ~axis_type:Weak (Int 3) [ 4 ]
  and kx = Ops.range ~axis_type:Weak (Int 3) [ 5 ] in
  let at b idx = Ops.cast (Ops.index b [ idx ]) Float32 in
  let sum =
    Ops.reduce
      (at x ((ci * int pp) + ((y + ky) * int p) + xx + kx)
      * at f ((oc * int c9) + (ci * int 9) + (ky * int 3) + kx))
      Add [ ci; ky; kx ]
  in
  let store =
    Ops.store (Ops.index out [ (oc * int ww) + (y * int w) + xx ]) sum
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ?opts_to_apply ())
    [ Ops.end_ store [ oc; y; xx ] ]

(* [k]'s program under the hand-coded optimisations [r] chooses for it, which
   must take a core, run on [d] over [inputs]: its first output. *)
let on_a_core (d, r) k inputs =
  let opts =
    let s = Postrange.Scheduler.v (k ?opts_to_apply:None ()) r in
    Postrange.Scheduler.convert_weak_to_global s;
    Postrange.Scheduler.applied_opts (Heuristic.hand_coded_optimizations s)
  in
  let prg = compiled_for r (k ?opts_to_apply:(Some opts) ()) in
  let wmmas = List.filter (is Wmma) (Ops.src (Ops.nth prg 1)) in
  less ~msg:"tensor cores" int ~than:(List.length wmmas) 0;
  List.assoc 0 (Run.on d prg inputs)

let of_ints v = Array.map (fun i -> `Float (Float.of_int i)) v

let conv_on device dt =
  let c, o, w = (16, 32, 32) in
  let p = w + 2 in
  let x = small_integers 1 (c * p * p) and f = small_integers 2 (o * c * 9) in
  let exact =
    Array.init
      (o * w * w)
      (fun e ->
        let oc = e / (w * w) and y = e / w mod w and xx = e mod w in
        let t = ref 0 in
        for ci = 0 to c - 1 do
          for ky = 0 to 2 do
            for kx = 0 to 2 do
              t :=
                !t
                + x.((ci * p * p) + ((y + ky) * p) + xx + kx)
                  * f.((oc * c * 9) + (ci * 9) + (ky * 3) + kx)
            done
          done
        done;
        `Float (Float.of_int !t))
  in
  let k ?opts_to_apply () = conv_kernel ?opts_to_apply dt (c, o, w) in
  equal (array Dtypes.value) exact
    (on_a_core (device ()) k [ (1, of_ints x); (2, of_ints f) ])

(* An out projection of [h] heads of [e] elements, each head's element of a row
   scaled by the row's [s] for that head, as attention's sinks scale it: [c[i,
   j] = Σ_g Σ_d dt(a[i, g, d] · s[i, g]) · w[g, d, j]]. The scale reads the head
   apart from its elements, so the sum keeps two reduce axes, a core taking one.
   Integers from -2 to 2 times scales of 1 or 2: every sum is exact. *)
let projection = (32, 4, 32, 64)

let projection_kernel ?opts_to_apply dt =
  let m, h, e, n = projection in
  let c = Shape.param ~shape:[ Ops.Int (m * n) ] 0 Float32
  and a = Shape.param ~shape:[ Ops.Int (m * h * e) ] 1 dt
  and s = Shape.param ~shape:[ Ops.Int (m * h) ] 2 Float32
  and w = Shape.param ~shape:[ Ops.Int (h * e * n) ] 3 dt in
  let he = h * e and en = e * n in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and g = Ops.range ~axis_type:Weak (Int h) [ 2 ]
  and d = Ops.range ~axis_type:Weak (Int e) [ 3 ] in
  let at x idx = Ops.cast (Ops.index x [ idx ]) Float32 in
  let scaled =
    Ops.cast
      (Ops.cast
         (at a ((i * int he) + (g * int e) + d)
         * Ops.index s [ (i * int h) + g ])
         dt)
      Float32
  in
  let sum =
    Ops.reduce (scaled * at w ((g * int en) + (d * int n) + j)) Add [ g; d ]
  in
  let store = Ops.store (Ops.index c [ (i * int n) + j ]) sum in
  Ops.sink
    ~kernel:(Ops.kernel_info ?opts_to_apply ())
    [ Ops.end_ store [ i; j ] ]

let projection_on device dt =
  let m, h, e, n = projection in
  let a = small_integers 1 (m * h * e) and w = small_integers 2 (h * e * n) in
  let sc = Array.init (m * h) (fun q -> 1 + (q mod 2)) in
  let exact =
    Array.init (m * n) (fun q ->
        let i = q / n and j = q mod n in
        let t = ref 0 in
        for g = 0 to h - 1 do
          for d = 0 to e - 1 do
            t :=
              !t
              + a.((i * h * e) + (g * e) + d)
                * sc.((i * h) + g)
                * w.((g * e * n) + (d * n) + j)
          done
        done;
        `Float (Float.of_int !t))
  in
  let k ?opts_to_apply () = projection_kernel ?opts_to_apply dt in
  equal (array Dtypes.value) exact
    (on_a_core (device ()) k
       [ (1, of_ints a); (2, of_ints sc); (3, of_ints w) ])

(* A product by a matrix of 4-bit codes, two to a byte, low code first: [c[i, j]
   = Σ_b Σ_h a[i, 2b + h] · (w[j, b] >> 4h & 15 - 8)]. The codes split the sum
   into bytes and a byte's two codes, which [a] reads at [2b + h]: the core
   takes the bytes, and the heuristic unrolls the codes. Integers from -2 to 2
   times codes from -8 to 7: every sum is exact. *)
let codes = (32, 32, 64)

let codes_kernel ?opts_to_apply dt =
  let m, bytes, n = codes in
  let c = Shape.param ~shape:[ Ops.Int (m * n) ] 0 Float32
  and a = Shape.param ~shape:[ Ops.Int (m * 2 * bytes) ] 1 dt
  and w = Shape.param ~shape:[ Ops.Int (n * bytes) ] 2 Uint8 in
  let row = 2 * bytes in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and b = Ops.range ~axis_type:Weak (Int bytes) [ 2 ]
  and h = Ops.range ~axis_type:Weak (Int 2) [ 3 ] in
  let byte = Ops.index w [ (j * int bytes) + b ] in
  let code =
    (byte lsr Ops.cast (h * int 4) Uint8) land Ops.int ~dtype:Uint8 15
  in
  let value =
    Ops.cast
      (Ops.cast (Ops.cast code Float32 - Ops.float ~dtype:Float32 8.) dt)
      Float32
  in
  let x = Ops.cast (Ops.index a [ (i * int row) + (b * int 2) + h ]) Float32 in
  let sum = Ops.reduce (x * value) Add [ b; h ] in
  let store = Ops.store (Ops.index c [ (i * int n) + j ]) sum in
  Ops.sink
    ~kernel:(Ops.kernel_info ?opts_to_apply ())
    [ Ops.end_ store [ i; j ] ]

let codes_on device dt =
  let m, bytes, n = codes in
  let a = small_integers 1 (m * 2 * bytes) in
  let w =
    let st = Random.State.make [| 3 |] in
    Array.init (n * bytes) (fun _ -> Random.State.int st 256)
  in
  let exact =
    Array.init (m * n) (fun q ->
        let i = q / n and j = q mod n in
        let t = ref 0 in
        for b = 0 to bytes - 1 do
          for h = 0 to 1 do
            let code = (w.((j * bytes) + b) lsr (4 * h)) land 15 in
            t := !t + (a.((i * 2 * bytes) + (2 * b) + h) * (code - 8))
          done
        done;
        `Float (Float.of_int !t))
  in
  let ((_, r) as device) = device () in
  let k ?opts_to_apply () = codes_kernel ?opts_to_apply dt in
  (* The ranges each whole upcast of the heuristic's opts splits, replayed: the
     codes, [h] of id 3. *)
  let unrolled =
    let module S = Postrange.Scheduler in
    let s = S.v (k ()) r in
    S.convert_weak_to_global s;
    let opts = S.applied_opts (Heuristic.hand_coded_optimizations s) in
    let s = S.copy s in
    List.filter_map
      (fun o ->
        let id =
          match o with
          | Opt.Split { axis; amount = 0; target = Upcast; _ } ->
              Some (Ops.axis_id (List.nth (S.rngs s) axis))
          | _ -> None
        in
        ignore (S.apply_opt s o);
        id)
      opts
  in
  equal ~msg:"the codes unrolled" (list (list int)) [ [ 3 ] ] unrolled;
  equal (array Dtypes.value) exact
    (on_a_core device k
       [ (1, of_ints a); (2, Array.map (fun v -> `Int (Bigint.of_int v)) w) ])

(* Products of several reduce axes on each GPU present, whose core takes one of
   them. *)
let cores_on kind =
  let narrow = [ Dtype.Float16; Dtype.Bfloat16 ] in
  let id = Format.asprintf "%a" Dtype.pp in
  group kind
    [
      cases
        "a convolution of three reduce axes takes a core and is the exact \
         result"
        ~id narrow
        (conv_on (fun () -> Gpus.in_c kind));
      cases
        "a projection over heads and their elements takes a core and is the \
         exact result"
        ~id narrow
        (projection_on (fun () -> Gpus.in_c kind));
      cases
        "a product by 4-bit codes, the core on their bytes and a byte's two \
         codes unrolled, is the exact result"
        ~id narrow
        (codes_on (fun () -> Gpus.in_c kind));
    ]

let tensor_cores_on_cuda =
  group "tensor cores on CUDA"
    [
      cases
        "a float32 operand by a widened bfloat16 takes no core, and is the \
         exact product"
        ~id:(fun (m, k, n) -> Printf.sprintf "[%d; %d] by [%d; %d]" m k k n)
        [ (16, 16, 16); (64, 64, 64) ]
        mixed_on_cuda;
      cases
        "a product summed in one step of the core, with the splits after it, \
         is the exact product" ~id:(Format.asprintf "%a" Dtype.pp)
        [ Dtype.Float16; Dtype.Bfloat16 ] (fun dt ->
          product_on_cuda (dt, (16, 1, 16), 0));
      prop ~count:24
        ~examples:
          [ (Dtype.Float16, (1, 1, 1), 0); (Dtype.Bfloat16, (1, 1, 1), 0) ]
        "a float16 or bfloat16 product of 1 to 4 tiles a side, summed in \
         float32 from 0, is the exact product"
        products_gen covered;
      prop ~count:12
        ~examples:[ (Dtype.Bfloat16, 1, 7); (Dtype.Float16, 3, 11) ]
        "a product summed in float32 has the same bits whether the core takes \
         one or two steps of K a trip"
        sums_gen sum_bits;
    ]

(* Tensor cores written by hand

   A kernel of [warps] warps, a [Local] range of warps and a [Warp] range of 32
   lanes, computes one product of CUDA's 8 x 16 x 16 bfloat16 tensor core a
   warp: each thread loads the elements of its fragments of A and B
   ({!Fragments.coords}), laid out by thread, and stores its four elements of
   the product. With [words], it loads each two elements as one 32-bit word and
   bitcasts its words to bfloat16. *)

let bf16_core =
  List.find
    (fun (tc : Tc.t) ->
      Dtype.equal tc.dtype_in Bfloat16 && Tc.dims tc = (8, 16, 16))
    Tc.cuda_sm80

let by_hand ~warps ~words =
  let w = Ops.range ~axis_type:Local (Int warps) [ 0 ]
  and lane = Ops.range ~axis_type:Warp (Int 32) [ 1 ] in
  let at n e = Ops.O.((((w * int 32) + lane) * int n) + int e) in
  let load p i = Ops.load (Ops.index p [ i ]) [] in
  let fragment slot n =
    let p = Shape.param ~shape:[ Int (warps * 32 * n) ] slot Bfloat16 in
    if words then
      let p = Ops.bitcast p Uint32 in
      Ops.bitcast
        (Shape.stack (List.init (n / 2) (fun i -> load p (at (n / 2) i))))
        Bfloat16
    else Shape.stack (List.init n (fun e -> load p (at n e)))
  in
  let zero = Ops.float ~dtype:Float32 0. in
  let d =
    Ops.wmma (fragment 1 8) (fragment 2 4)
      ~acc:(Shape.stack [ zero; zero; zero; zero ])
      ~dims:(8, 16, 16) ~threads:32
  in
  let out = Shape.param ~shape:[ Int (warps * 32 * 4) ] 0 Float32 in
  let store e =
    Ops.store
      (Ops.index out [ at 4 e ])
      (Ops.index d [ Ops.int ~dtype:Int32 e ])
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
    [ Ops.end_ (Ops.group (List.init 4 store)) [ w; lane ] ]

(* Warp [k]'s A, 16 by 16, and B, 16 by 8, of integers from -2 to 2, laid out as
   its threads' fragments, and the product's elements as they hold them. *)
let by_hand_on_cuda (warps, words) =
  let d, r = on_cuda () in
  let fa, fb, fc = Fragments.coords bf16_core in
  let a = Array.init warps (fun k -> small_integers (2 * k) 256)
  and b = Array.init warps (fun k -> small_integers ((2 * k) + 1) 128) in
  let laid frag n x =
    Array.init
      (warps * 32 * n)
      (fun i ->
        let k = i / (32 * n) and lane = i / n mod 32 and e = i mod n in
        let row, col = frag.(lane).(e) in
        `Float (Float.of_int (x k row col)))
  in
  let a_at k row col = a.(k).((row * 16) + col)
  and b_at k row col = b.(k).((row * 8) + col) in
  let product k row col =
    let s = ref 0 in
    for q = 0 to 15 do
      s := !s + (a_at k row q * b_at k q col)
    done;
    !s
  in
  let prg = compiled_for r (by_hand ~warps ~words) in
  equal (array Dtypes.value) (laid fc 4 product)
    (List.assoc 0 (Run.on d prg [ (1, laid fa 8 a_at); (2, laid fb 4 b_at) ]))

(* [D[i] = bitcast uint16 (lane i of the bitcast of four words to eight
   bfloat16)]: the lanes of a bitcast are the words' halves, the low half
   first. *)
let halves () =
  let w = Shape.param ~shape:[ Int 4 ] 1 Uint32 in
  let d = Shape.param ~shape:[ Int 8 ] 0 Uint16 in
  let lanes =
    Ops.bitcast
      (Shape.stack
         (List.init 4 (fun i ->
              Ops.load (Ops.index w [ Ops.int ~dtype:Int32 i ]) [])))
      Bfloat16
  in
  let store e =
    Ops.store
      (Ops.index d [ Ops.int ~dtype:Int32 e ])
      (Ops.bitcast (Ops.index lanes [ Ops.int ~dtype:Int32 e ]) Uint16)
  in
  Ops.sink ~kernel:(Ops.kernel_info ~opts_to_apply:[] ()) (List.init 8 store)

let words_values l =
  Array.of_list (List.map (fun n -> `Int (Bigint.of_int n)) l)

let halves_of words =
  Array.of_list
    (List.concat_map
       (fun w -> [ w land 0xffff; w lsr 16 ])
       (Array.to_list words))

let words_gen =
  Gen.array ~size:(Gen.constant 4)
    (Gen.frequency
       [
         (3, Gen.int_range 0 0xffff_ffff);
         (* Quiet and signalling NaNs, infinities, a subnormal and -0. *)
         (1, Gen.of_list [ 0x7fc0_ffc1; 0xff80_7f80; 0x8000_0001; 0x7fbf_ffbf ]);
       ])

let bitcast_halves run words =
  equal (array Dtypes.value)
    (words_values (Array.to_list (halves_of words)))
    (List.assoc 0 (run (Array.to_list words)))

let tensor_cores_by_hand =
  group "tensor cores written by hand"
    [
      cases
        "a warp per product, lanes a warp range, gives each warp's exact \
         product"
        ~id:(fun (warps, words) ->
          Printf.sprintf "%d warps%s" warps (if words then ", words" else ""))
        [ (1, false); (4, false); (1, true); (4, true) ]
        by_hand_on_cuda;
      test "a tensor core's operand bitcast from words lowers for CUDA"
        (fun () ->
          let prg = Codegen.to_program (by_hand ~warps:1 ~words:true) sm_89 in
          let wmmas = List.filter (is Wmma) (Ops.src (Ops.nth prg 1)) in
          equal ~msg:"tensor cores" int 1 (List.length wmmas));
      prop
        "a bitcast of words to bfloat16 lanes takes each word's low half \
         first, on the host"
        words_gen
        (bitcast_halves (fun words ->
             Run.on_host
               (Codegen.to_program (halves ()) (Lazy.force host))
               [ (1, words_values words) ]));
      prop ~count:20
        "a bitcast of words to bfloat16 lanes takes each word's low half \
         first, on CUDA"
        words_gen
        (bitcast_halves (fun words ->
             let d, r = on_cuda () in
             Run.on d (compiled_for r (halves ())) [ (1, words_values words) ]));
    ]

(* Kernels whose builder fixed their threads

   [fixed_gs] workgroups [g] of [fixed_ls] threads [l], each thread staging a
   value through workgroup memory, a barrier, and reading its neighbour's. The
   builder sized the workgroup memory for one workgroup and the registers for
   one thread, and kept the barriers where every thread reaches them; given no
   optimisation to apply, lowering must keep its threads as they are. *)

let fixed_gs = 8
let fixed_ls = 32
let fixed_flags = [| 1; 0; 1; 1; 0; 0; 1; 0 |]
let fixed_tiles = 3
let fixed_n = fixed_gs * fixed_ls
let fixed_tile_count = fixed_gs * fixed_tiles
let fixed_rows = fixed_tile_count * fixed_ls

(* A tensor core's 16x8 product and 16x16 operand per workgroup. *)
let fixed_c = fixed_gs * 128
let fixed_a = fixed_gs * 256
let sentinel = -7.

module Fixed = struct
  open Ops.O

  let int = Ops.int
  let i32 n = Ops.int ~dtype:Int32 n
  let ld b i = Ops.load (Ops.index b [ i ]) []
  let st b i v = Ops.store (Ops.index b [ i ]) v
  let param slot n dt = Shape.param ~shape:[ Int n ] slot dt
  let local n = Shape.placeholder ~slot:10 ~addrspace:Local [ n ] Float32
  let workgroup () = Ops.range ~axis_type:Global (Int fixed_gs) [ 0 ]
  let thread () = Ops.range ~axis_type:Local (Int fixed_ls) [ 1 ]
  let next l = (l + int 1) % int fixed_ls

  (* A loop of one trip where [c] holds and none elsewhere. *)
  let guard c =
    Ops.range ~axis_type:Loop ~dtype:Int32 (Sym (Ops.cast c Int32)) [ 3 ]

  let kernel name l = Ops.sink ~kernel:(Ops.kernel_info ~name ()) l

  (* [out[g*ls + l] = 2 * inp[g*ls + (l + 1) % ls]], where [flags[g]] holds if
     [guarded]. *)
  let neighbours ~guarded =
    let out = param 0 fixed_n Float32
    and inp = param 1 fixed_n Float32
    and flags = param 2 fixed_gs Int32 in
    let g = workgroup () and l = thread () in
    let row j = (g * int fixed_ls) + j in
    let s = guard (ld flags g <> i32 0) in
    let inp = if guarded then Ops.after inp [ s ] else inp in
    let w = st (local fixed_ls) l (ld inp (row l) * Ops.float 2.) in
    let back = ld (Ops.after (local fixed_ls) [ w ]) (next l) in
    let store = st out (row l) back in
    let store = if guarded then Ops.end_ store [ s ] else store in
    kernel
      (if guarded then "neighbours" else "neighbours_unguarded")
      [ Ops.end_ store [ g; l ] ]

  (* [neighbours] over [fixed_tiles] tiles [t] of a workgroup, each under its
     flag: each tile's own row of [out], or their sum in a register. *)
  let tiles ~sum =
    let out = param 0 (if sum then fixed_n else fixed_rows) Float32
    and inp = param 1 fixed_rows Float32
    and flags = param 2 fixed_tile_count Int32 in
    let g = workgroup () and l = thread () in
    let t = Ops.range ~axis_type:Loop (Int fixed_tiles) [ 2 ] in
    let tile = (g * int fixed_tiles) + t in
    let s = guard (ld flags tile <> i32 0) in
    let row j = (tile * int fixed_ls) + j in
    let w =
      st (local fixed_ls) l (ld (Ops.after inp [ s ]) (row l) * Ops.float 2.)
    in
    let back = ld (Ops.after (local fixed_ls) [ w ]) (next l) in
    if not sum then
      let tile_loop = Ops.end_ (Ops.end_ (st out (row l) back) [ s ]) [ t ] in
      kernel "tiles" [ Ops.end_ tile_loop [ g; l ] ]
    else
      let acc = Shape.placeholder ~slot:11 ~addrspace:Reg [ 1 ] Float32 in
      let init = st acc (int 0) (Ops.float 0.) in
      let acc_t = Ops.after acc [ init; t ] in
      let add = st acc_t (int 0) (ld acc_t (int 0) + back) in
      let tile_loop = Ops.end_ (Ops.end_ add [ s ]) [ t ] in
      let total = ld (Ops.after acc [ tile_loop ]) (int 0) in
      kernel "tile_sums"
        [ Ops.end_ (st out ((g * int fixed_ls) + l) total) [ g; l ] ]

  (* Per workgroup, one warp's C (16x8 f32) = A (16x16 bf16) B (16x8), B given
     transposed and staged in workgroup memory, where [flags[g]] holds. *)
  let product () =
    let out = param 0 fixed_c Float32
    and a = param 1 fixed_a Bfloat16
    and bt = param 2 fixed_c Bfloat16
    and flags = param 3 fixed_gs Int32 in
    let g = workgroup () and lane = Ops.range ~axis_type:Warp (Int 32) [ 1 ] in
    let s = guard (ld flags g <> i32 0) in
    let a = Ops.after a [ s ] and bt = Ops.after bt [ s ] in
    let bs = Shape.placeholder ~slot:10 ~addrspace:Local [ 128 ] Bfloat16 in
    let copies =
      Ops.group
        (List.init 4 (fun e ->
             let i = (lane * int 4) + int e in
             st bs i (ld bt ((g * int 128) + i))))
    in
    let bs = Ops.after bs [ copies ] in
    let gq = lane // int 4 and c0 = int 2 * (lane % int 4) in
    let g8 = gq + int 8 in
    let am r c = ld a ((g * int 256) + (r * int 16) + c) in
    let bm k = ld bs ((gq * int 16) + k) in
    let afrag =
      Shape.stack
        [
          am gq c0;
          am gq (c0 + int 1);
          am g8 c0;
          am g8 (c0 + int 1);
          am gq (c0 + int 8);
          am gq (c0 + int 9);
          am g8 (c0 + int 8);
          am g8 (c0 + int 9);
        ]
    in
    let bfrag =
      Shape.stack [ bm c0; bm (c0 + int 1); bm (c0 + int 8); bm (c0 + int 9) ]
    in
    let zero = Ops.float ~dtype:Float32 0. in
    let d =
      Ops.wmma afrag bfrag
        ~acc:(Shape.stack [ zero; zero; zero; zero ])
        ~dims:(8, 16, 16) ~threads:32
    in
    let elt e = Ops.index d [ i32 e ] in
    let at r c = (g * int 128) + (r * int 8) + c in
    let stores =
      [
        st out (at gq c0) (elt 0);
        st out (at gq (c0 + int 1)) (elt 1);
        st out (at g8 c0) (elt 2);
        st out (at g8 (c0 + int 1)) (elt 3);
      ]
    in
    kernel "product"
      [ Ops.end_ (Ops.end_ (Ops.group stores) [ s ]) [ g; lane ] ]

  (* [neighbours ~guarded:true] under its thread's flag in place of its
     workgroup's: the loop that holds the barrier may run a different number of
     trips in each thread of a workgroup. *)
  let by_thread () =
    let out = param 0 fixed_n Float32
    and inp = param 1 fixed_n Float32
    and flags = param 2 fixed_ls Int32 in
    let g = workgroup () and l = thread () in
    let row j = (g * int fixed_ls) + j in
    let s = guard (ld flags l <> i32 0) in
    let w =
      st (local fixed_ls) l (ld (Ops.after inp [ s ]) (row l) * Ops.float 2.)
    in
    let back = ld (Ops.after (local fixed_ls) [ w ]) (next l) in
    kernel "by_thread"
      [ Ops.end_ (Ops.end_ (st out (row l) back) [ s ]) [ g; l ] ]
end

let fixed_kernels =
  [
    ("a guarded neighbour", fun () -> Fixed.neighbours ~guarded:true);
    ("an unguarded neighbour", fun () -> Fixed.neighbours ~guarded:false);
    ("guarded tiles", fun () -> Fixed.tiles ~sum:false);
    ("guarded tiles summed in a register", fun () -> Fixed.tiles ~sum:true);
    ("a guarded tensor core", Fixed.product);
  ]

let fixed_inputs = Array.init fixed_n (fun i -> Float.of_int (i mod 97) +. 0.25)

let neighbours_expected ~guarded =
  Array.init (fixed_gs * fixed_ls) (fun i ->
      let g = i / fixed_ls and l = i mod fixed_ls in
      if guarded && fixed_flags.(g) = 0 then `Float sentinel
      else `Float (2. *. fixed_inputs.((g * fixed_ls) + ((l + 1) mod fixed_ls))))

let neighbours_on_cuda guarded =
  let d, r = on_cuda () in
  let prg = compiled_for r (Fixed.neighbours ~guarded) in
  let floats a = Array.map (fun x -> `Float x) a in
  let ints a = Array.map (fun n -> `Int (Bigint.of_int n)) a in
  equal (array Dtypes.value)
    (neighbours_expected ~guarded)
    (List.assoc 0
       (Run.on d prg
          [
            (0, floats (Array.make (fixed_gs * fixed_ls) sentinel));
            (1, floats fixed_inputs);
            (2, ints fixed_flags);
          ]))

let fixed_threads =
  group "kernels whose builder fixed their threads"
    [
      cases "the hand-coded optimisations apply none, for CUDA, to" ~id:fst
        fixed_kernels (fun (_, k) ->
          equal (list Kernel_opts.opt) []
            (kernel_info (Codegen.full_rewrite_to_sink (k ()) sm_89))
              .applied_opts);
      cases
        "a thread reads its neighbour's staged value, where its workgroup's \
         flag holds, on CUDA"
        ~id:(fun guarded -> if guarded then "guarded" else "unguarded")
        [ true; false ] neighbours_on_cuda;
    ]

(* Lowering's choices and checks *)

(* The heuristic's optimisations of [k] for [ren], chosen on the kernel that
   lowering optimises: [k] prepared, its weak output axes made global. *)
let heuristic_of k ren =
  let s = Postrange.Scheduler.v (Codegen.prepared k) ren in
  Postrange.Scheduler.convert_weak_to_global s;
  Postrange.Scheduler.applied_opts (Heuristic.hand_coded_optimizations s)

let applied u = (kernel_info u).applied_opts

(* A recorded kernel listing no optimisation, named so that no other test makes
   its program. *)
let unlisted name row_name =
  Ops.replace (kernel_of row_name) ~arg:(Kernel (Ops.kernel_info ~name ()))

let takes_the_heuristic () =
  let k = unlisted "heuristic" "sum_clang" in
  let chosen = heuristic_of k x86 in
  not_equal (list Kernel_opts.opt) ~msg:"the heuristic's" [] chosen;
  equal (list Kernel_opts.opt) ~msg:"applied" chosen
    (applied (Codegen.full_rewrite_to_sink k x86));
  equal (list Kernel_opts.opt) ~msg:"applied under NOOPT" []
    (applied
       (Setting.context
          [ B (Setting.noopt, true) ]
          (fun () -> Codegen.full_rewrite_to_sink k x86)))

let buffering_takes_none () =
  let k = unlisted "buffered" "stage_then_reduce_cuda" in
  not_equal (list Kernel_opts.opt) ~msg:"the heuristic's" []
    (heuristic_of k sm_89);
  equal (list Kernel_opts.opt) ~msg:"applied" []
    (applied (Codegen.full_rewrite_to_sink k sm_89))

(* Registers are each thread's own at any split. *)
let buffering_in_registers_takes_the_heuristic () =
  let k = unlisted "buffered" "reg_stage_then_reduce_clang" in
  let chosen = heuristic_of k x86 in
  not_equal (list Kernel_opts.opt) ~msg:"the heuristic's" [] chosen;
  equal (list Kernel_opts.opt) ~msg:"applied" chosen
    (applied (Codegen.full_rewrite_to_sink k x86))

let prints_at_debug_5 () =
  let k = fresh_kernel () in
  let shown () = Uir.render k in
  let colourless = [ Setting.B (Setting.no_color, true) ] in
  let printed = Setting.context colourless shown in
  ignore
    (Setting.context
       (B (Setting.debug, 5) :: colourless)
       (fun () -> Codegen.full_rewrite_to_sink k sm_89));
  contains ~sub:printed (output ())

(* Two loops of one identity: over [i < 5] and [j < 7] within it, of [out[8 i +
   j] = 1]; so over [j < 5], the two of two axis types; over [i < 5], around one
   repeated until [out[i]] is 1, or beside one repeated until [out[0]] is; or
   two repeated so, one after the other. Or a loop over [j < 4] that nothing
   closes. *)
let alike loops =
  let out = Shape.placeholder ~slot:0 [ 64 ] Float32 in
  let set out at = Ops.store (Ops.index out [ at ]) (Ops.float 1.) in
  let loop ?(axis_type = Ops.Axis_type.Loop) trips =
    Ops.range ~axis_type (Int trips) [ 3 ]
  in
  let i = loop 5 in
  let repeated ?(until = Ops.O.int 0) loop =
    let step = set (Ops.after out [ loop ]) until in
    let read = Ops.load (Ops.index (Ops.after out [ step ]) [ until ]) [] in
    Ops.backedge step ~loop ~cond:(Ops.lt read (Ops.float 1.))
  in
  let effects =
    match loops with
    | `Within ->
        let j = loop 7 in
        [ Ops.end_ (set out Ops.O.((i * int 8) + j)) [ i; j ] ]
    | `Kinds ->
        let i = loop ~axis_type:Global 5 and j = loop ~axis_type:Weak 5 in
        [ Ops.end_ (set out Ops.O.((i * int 8) + j)) [ i; j ] ]
    | `Around -> [ Ops.end_ (repeated ~until:i (Ops.loop 3)) [ i ] ]
    | `Beside -> [ Ops.end_ (set out i) [ i ]; repeated (Ops.loop 3) ]
    | `Repeated ->
        let before = repeated (Ops.loop 3) in
        let start = Ops.after (Ops.v Op.Noop) [ before ] in
        [ repeated (Ops.range ~dtype:Void (Sym start) [ 3 ]) ]
    | `Open -> [ set out (loop 4) ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"alike" ~opts_to_apply:[] ()) effects

(* 32 rows of 8 products, 4 rows a trip, stored at an index that adds the column
   to the variable's term before the row. *)
let rows_by_fours =
  let i = Ops.range ~axis_type:Weak (Int 32) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 8) [ 1 ]
  and n = Ops.variable "n" (Dtype.Value.of_int 0) (Dtype.Value.of_int 1) in
  let buffer slot = Shape.param ~shape:[ Ops.Int 520 ] slot Float32 in
  let open Ops.O in
  let read slot = Ops.index (buffer slot) [ (i * int 16) + j ] in
  let out = Ops.index (buffer 0) [ (n * int 8) + j + (i * int 16) ] in
  let upcast axis amount =
    Opt.Split { axis; amount; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ upcast 1 0; upcast 0 4 ] ())
    [ Ops.end_ (Ops.store out (read 1 * read 2)) [ i; j ] ]

let orders_axes (arch, lanes) =
  let ren = Riscv64.renderer (target "CPU" "RISCV64" arch) in
  let products =
    Ops.toposort ~calls:Skip (Codegen.blocked_sums rows_by_fours ren)
    |> List.filter (fun u ->
        Ops.op u = Op.Mul && Dtype.equal (Ops.dtype u) Float32)
  in
  equal (list string) ~msg:"lanes"
    [ Ops.repr_shape (List.map (fun n -> Ops.Int n) lanes) ]
    (List.map (fun u -> Ops.repr_shape (Shape.shape u)) products)

(* Four floats that a kernel holds in registers, 2 written to the first, and the
   first of [from] written to a parameter. *)
let held = Shape.placeholder ~slot:1 ~addrspace:Reg [ 4 ] Dtype.Float32
let first from = Ops.index from [ Ops.int 0 ]
let two = Ops.store (first held) (Ops.float ~dtype:Float32 2.)

let copied_out from =
  Ops.store (first (Shape.param ~shape:[ Int 1 ] 0 Float32)) (first from)

let lowering =
  group "full_rewrite_to_sink"
    [
      cases
        "stored lanes come last in a vector register, and stay in their order \
         without one"
        ~id:fst
        [ ("riscv64,rv64gc,v", [ 4; 8 ]); ("riscv64,rv64gc", [ 8; 4 ]) ]
        orders_axes;
      cases "a load of registers" ~id:fst
        [
          ("is refused where another store holds the write it lost", [ two ]);
          ("is refused where the write is lost with its order", []);
        ]
        (fun (_, others) ->
          let kernel = Ops.kernel_info ~name:"lost" ~opts_to_apply:[] () in
          let k = Ops.sink ~kernel (copied_out held :: others) in
          let lower level =
            Setting.context
              [ B (Setting.spec, level) ]
              (fun () -> ignore (Codegen.full_rewrite_to_sink k sm_89))
          in
          lower 0;
          raises_match
            (Exn.invalid_arg
               ~sub:"kernel lost: a load of its own 4 dtypes.f32 in registers")
            (fun () -> lower 1));
      test
        "a kernel that lists no optimisation and asks for no beam takes the \
         heuristic's, or none under NOOPT"
        takes_the_heuristic;
      test
        "a kernel that buffers values in workgroup memory takes none of the \
         heuristic's"
        buffering_takes_none;
      test "a kernel that buffers values in registers takes the heuristic's"
        buffering_in_registers_takes_the_heuristic;
      test "prints the kernel it lowers from DEBUG 5" prints_at_debug_5;
      test
        "refuses a barrier it places in a loop whose trips may differ between \
         a workgroup's threads" (fun () ->
          raises_match
            (Exn.invalid_arg ~sub:"kernel by_thread: a barrier runs in loop")
            (fun () -> Codegen.full_rewrite_to_sink (Fixed.by_thread ()) sm_89));
      test
        "accepts a barrier it places in a loop whose trips are its workgroup's"
        (fun () ->
          ignore
            (Codegen.full_rewrite_to_sink
               (Fixed.neighbours ~guarded:true)
               sm_89));
      cases "each loop has an identity where a range bounds another" ~id:fst
        [
          ("a sum of sums reads another", `Nested);
          ("a sum and a maximum read another", `Beside);
        ]
        (fun (_, reductions) ->
          let i = Ops.range ~axis_type:Loop (Int 4) [ 0 ] in
          let j = Ops.range ~axis_type:Loop (Sym Ops.O.(i + int 1)) [ 1 ] in
          let x = Shape.placeholder ~slot:1 [ 16 ] Float32 in
          let term = Ops.load (Ops.index x [ Ops.O.((i * int 4) + j) ]) [] in
          let nested x = Ops.reduce (Ops.reduce x Add [ j ]) Add [ i ] in
          let over op x = Ops.reduce x op [ i; j ] in
          let value =
            match reductions with
            | `Nested -> nested (Ops.mul term (nested term))
            | `Beside ->
                let scaled = Ops.mul term (over Add term) in
                Ops.add (over Add scaled) (over Max scaled)
          in
          let y = Shape.placeholder ~slot:0 [ 1 ] Float32 in
          let stored = Ops.store (Ops.index y [ Ops.O.int 0 ]) value in
          let kernel = Ops.kernel_info ~name:"scaled" ~opts_to_apply:[] () in
          let sink = Ops.sink ~kernel [ stored ] in
          let sink = Codegen.full_rewrite_to_sink sink sm_89 in
          let loops = List.filter (is Range) (Ops.toposort ~calls:Skip sink) in
          let ids = List.sort_uniq compare (List.map Ops.axis_id loops) in
          equal ~msg:"loops" int 4 (List.length loops);
          equal ~msg:"identities" int 4 (List.length ids));
      prop
        "two sums that share a loop, one over a loop inside it too, each add \
         their terms in order"
        ~count:30
        (Gen.array ~size:(Gen.constant 15) (Gen.float_range 0.5 1.5))
        (fun xs ->
          let i = Ops.range ~axis_type:Weak (Int 3) [ 0 ]
          and j = Ops.range ~axis_type:Weak (Int 5) [ 1 ] in
          let at slot n i =
            Ops.index (Shape.param ~shape:[ Int n ] slot Float32) [ i ]
          in
          let whole = Ops.reduce (at 1 15 Ops.O.((i * int 5) + j)) Add [ i; j ]
          and first = Ops.reduce (at 1 15 i) Add [ i ] in
          let store k v = Ops.store (at 0 2 (Ops.O.int k)) v in
          let kernel = Ops.kernel_info ~opts_to_apply:[] () in
          let sink = Ops.sink ~kernel [ store 0 first; store 1 whole ] in
          let ren = Toy.renderer { general = 24; vector = 32 } in
          let lines = Ops.src (Ops.nth (Codegen.linearize sink ren) 1) in
          let float32 x = Int32.(float_of_bits (bits_of_float x)) in
          let xs = Array.map float32 xs in
          let inputs = [ (1, Array.map (fun x -> `Float x) xs) ] in
          let sum n =
            Array.fold_left (fun s x -> float32 (s +. x)) 0. (Array.sub xs 0 n)
          in
          let stored (s : Toy.store) = (s.element, (s.value :> Dtype.const)) in
          equal
            (list (pair int Dtypes.const))
            [ (0, `Float (sum 3)); (1, `Float (sum 15)) ]
            (List.sort compare (List.map stored (Toy.run ~inputs lines))));
      cases "a kernel two of whose loops have one identity is refused" ~id:fst
        [
          ("inside the other", (`Within, "below 5 and one below 7"));
          ("of another axis type", (`Kinds, "below 5 and one below 5"));
          ("around one repeated", (`Around, "unbounded and one below 5"));
          ("beside one repeated", (`Beside, "below 5 and one unbounded"));
          ("both repeated", (`Repeated, "unbounded and one unbounded"));
        ]
        (fun (_, (loops, bounds)) ->
          let sub =
            Printf.sprintf
              "kernel alike: two loops have the identity 3, one %s: give each \
               loop a number of its own"
              bounds
          in
          raises_match (Exn.invalid_arg ~sub) (fun () ->
              Codegen.full_rewrite_to_sink (alike loops) sm_89));
      test "a kernel that leaves a loop open is refused" (fun () ->
          raises_match
            (Exn.invalid_arg
               ~sub:"kernel alike: nothing closes the loop 3: end it")
            (fun () -> Codegen.full_rewrite_to_sink (alike `Open) sm_89));
      test "two ordered loops, one loading what the other stores, are refused"
        (fun () ->
          let r = Ops.range (Int 4) [ 0 ] in
          let at slot i =
            Ops.index (Shape.param ~shape:[ Int 4 ] slot Dtype.Int32) [ i ]
          in
          let mirrored = Ops.load (at 1 Ops.O.(Ops.int 3 - r)) [] in
          let sum = Ops.reduce mirrored Op.Add [ r ] in
          let copy = Ops.store (at 1 r) (Ops.load (at 2 r) []) in
          let sink =
            Ops.sink
              ~kernel:(Ops.kernel_info ~name:"mirrored" ())
              [ Ops.store (at 0 (Ops.int 0)) sum; Ops.end_ copy [ r ] ]
          in
          raises_match
            (Exn.invalid_arg
               ~sub:
                 "kernel mirrored: two loops over 0, neither after the other, \
                  and one loads what the other stores in PARAM 1: store after \
                  the loop that loads (Ops.after), and where each loads what \
                  the other stores, load a copy") (fun () ->
              Codegen.full_rewrite_to_sink sink sm_89));
    ]

(* Reduces under a uniform gate

   [out[i, j]] is the sum, or the maximum, over [k] of [a[i, k] * b[k, j]] where
   a gate holds and another value, or none, elsewhere. Rows come in blocks of
   [gate_block]: [fl[i / gate_block]] counts the rows of [i]'s block that hold a
   value, 0 for a block of padding. Rows past their block's count, and every row
   of a block of padding, read NaN and infinities from [a], which no value read
   may show. *)

let gate_block = 64

type gate =
  | Stored  (** [where (fl <> 0, Σ, Invalid)]: [out] keeps its sentinel. *)
  | Selected  (** [where (fl <> 0, Σ, -1)]. *)
  | Rejected  (** [where (fl = 0, -1, Σ)]. *)
  | Per_row  (** [where (fl <> 0 && i % 64 < fl, Σ, Invalid)]. *)
  | Maximum  (** [where (fl <> 0, max, Invalid)]. *)

let gate_name = function
  | Stored -> "stored"
  | Selected -> "selected"
  | Rejected -> "rejected"
  | Per_row -> "per row"
  | Maximum -> "maximum"

let gates = [ Stored; Selected; Rejected; Per_row; Maximum ]
let rest_value = -1.

module Gated = struct
  open Ops.O

  let i32 n = Ops.int ~dtype:Int32 n
  let ld b i = Ops.load (Ops.index b [ i ]) []
  let param slot n dt = Shape.param ~shape:[ Int n ] slot dt

  let f32 x =
    if Dtype.equal (Ops.dtype x) Float32 then x else Ops.cast x Float32

  (* [gated gate ~fl ~i r] is [r] under [gate], read at row [i] of blocks of
     [block] rows. *)
  let gated ?(block = gate_block) gate ~fl ~i r =
    let count = ld fl (i // int block) in
    let on = count <> i32 0 in
    let rest = Ops.float ~dtype:Float32 rest_value in
    let none = Shape.const_like r `Invalid in
    match gate with
    | Stored | Maximum -> Ops.where on r none
    | Selected -> Ops.where on r rest
    | Rejected -> Ops.where (Ops.eq count (i32 0)) rest r
    | Per_row ->
        let row = Ops.cast (i % int block) Int32 in
        Ops.where (on land (row < count)) r none

  let kernel ?opts_to_apply stores =
    Ops.sink ~kernel:(Ops.kernel_info ?opts_to_apply ()) stores

  let product ?opts_to_apply ?(block = gate_block) gate ~dt (m, k, n) =
    let out = param 0 Stdlib.(m * n) Float32
    and a = param 1 Stdlib.(m * k) dt
    and b = param 2 Stdlib.(k * n) dt
    and fl = param 3 Stdlib.(m / block) Int32 in
    let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
    and j = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
    let kk = Ops.range ~axis_type:Weak (Int k) [ 2 ] in
    let x = f32 (ld a ((i * int k) + kk)) * f32 (ld b ((kk * int n) + j)) in
    let rop = match gate with Maximum -> Op.Max | _ -> Op.Add in
    let v = gated ~block gate ~fl ~i (Ops.reduce x rop [ kk ]) in
    let store = Ops.store (Ops.index out [ (i * int n) + j ]) v in
    kernel ?opts_to_apply [ Ops.end_ store [ i; j ] ]

  (* [out] gated as [Stored], and [out2[i, j] = Σ a[i, k] b2[k, j]] ungated: two
     sums over one loop. *)
  let shared (m, k, n) =
    let out = param 0 Stdlib.(m * n) Float32
    and a = param 1 Stdlib.(m * k) Float32
    and b = param 2 Stdlib.(k * n) Float32
    and fl = param 3 Stdlib.(m / gate_block) Int32
    and out2 = param 4 Stdlib.(m * n) Float32
    and b2 = param 5 Stdlib.(k * n) Float32 in
    let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
    and j = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
    let kk = Ops.range ~axis_type:Weak (Int k) [ 2 ] in
    let sum b =
      Ops.reduce
        (ld a ((i * int k) + kk) * ld b ((kk * int n) + j))
        Op.Add [ kk ]
    in
    let at = (i * int n) + j in
    let stores =
      Ops.group
        [
          Ops.store (Ops.index out [ at ]) (gated Stored ~fl ~i (sum b));
          Ops.store (Ops.index out2 [ at ]) (sum b2);
        ]
    in
    kernel [ Ops.end_ stores [ i; j ] ]

  (* [out[i] = Σ a[i, k] x[k]], gated as [Stored]. *)
  let matvec ?opts_to_apply (m, k) =
    let out = param 0 m Float32
    and a = param 1 Stdlib.(m * k) Float32
    and x = param 2 k Float32
    and fl = param 3 Stdlib.(m / gate_block) Int32 in
    let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
    and kk = Ops.range ~axis_type:Weak (Int k) [ 1 ] in
    let sum = Ops.reduce (ld a ((i * int k) + kk) * ld x kk) Op.Add [ kk ] in
    let store = Ops.store (Ops.index out [ i ]) (gated Stored ~fl ~i sum) in
    kernel ?opts_to_apply [ Ops.end_ store [ i ] ]

  (* [out[i, j] = Σ a[i, k] b[k, j]] for the rows on the [side] of [h] that
     holds, whose loads of [a] the same condition gates, and [-1] for the
     others: the gate's clause bounds the loop it gates loads in. No
     optimisation makes [i] lanes. *)
  let some_rows side h (m, k, n) =
    let out = param 0 Stdlib.(m * n) Float32
    and a = param 1 Stdlib.(m * k) Float32
    and b = param 2 Stdlib.(k * n) Float32 in
    let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
    and j = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
    let kk = Ops.range ~axis_type:Weak (Int k) [ 2 ] in
    let before = i < int h in
    let holds =
      match side with `First -> before | `Last -> Ops.logical_not before
    in
    let at = Ops.where holds ((i * int k) + kk) (Shape.const_like i `Invalid) in
    let x = Ops.load (Ops.index a [ at ]) [] * ld b ((kk * int n) + j) in
    let sum = Ops.reduce x Op.Add [ kk ] in
    let rest = Ops.float ~dtype:Float32 rest_value in
    let v =
      match side with
      | `First -> Ops.where before sum rest
      | `Last -> Ops.where before rest sum
    in
    let store = Ops.store (Ops.index out [ (i * int n) + j ]) v in
    kernel ~opts_to_apply:[] [ Ops.end_ store [ i; j ] ]
end

(* Whether row [i] holds a value under [gate] and the counts [fl] of blocks of
   [block] rows. *)
let holds ?(block = gate_block) gate fl i =
  let count = fl.(i / block) in
  match gate with
  | Per_row -> count <> 0 && i mod block < count
  | Stored | Selected | Rejected | Maximum -> count <> 0

(* [size] of -2, -1, 1 and 2: no product is a zero, whose sign a maximum of
   zeros leaves open, and every sum of at most 256 is exact. *)
let nonzero seed size =
  let st = Random.State.make [| seed |] in
  Array.init size (fun _ -> [| -2.; -1.; 1.; 2. |].(Random.State.int st 4))

(* The operands of a product of a shape [(m, k, n)]: [m] rows of [k] {!nonzero}
   and [k] rows of [n], each of a seed the shape gives. *)
let operands (m, k, n) = (nonzero (m + k + n) (m * k), nonzero (k + n) (k * n))

(* [a], of rows of [k], with NaN and infinities in the rows that hold no value
   under [gate] and the counts [fl], which no value read may show. *)
let poisoned ?block gate fl k a =
  let poison = [| Float.nan; Float.infinity; Float.neg_infinity |] in
  Array.mapi
    (fun e x -> if holds ?block gate fl (e / k) then x else poison.(e mod 3))
    a

let reduce_of = function Maximum -> Op.Max | _ -> Op.Add

(* Each element of the product of [a] by [b], of [shape], reduced by [rop] from
   its identity: their sum, or their maximum. The operands are whole numbers of
   at most 2, so a sum of a row is exact in any order, and [Sys.opaque_identity]
   keeps the compiler from fusing a product into its sum. *)
let reduced rop (m, k, n) a b =
  let identity = match rop with Op.Max -> Float.neg_infinity | _ -> 0. in
  let out = Array.make (m * n) identity in
  for i = 0 to m - 1 do
    for j = 0 to n - 1 do
      let acc = ref identity in
      for q = 0 to k - 1 do
        let x = Sys.opaque_identity (a.((i * k) + q) *. b.((q * n) + j)) in
        acc := if rop = Op.Max then Float.max !acc x else !acc +. x
      done;
      out.((i * n) + j) <- !acc
    done
  done;
  out

(* What [out] holds under [gate] and the counts [fl]: each row's [reduced] where
   it holds a value, else [-1] for a selection and the sentinel the output
   started with for a gated store. *)
let gated_expected ?block gate fl n reduced =
  Array.mapi
    (fun e x ->
      if holds ?block gate fl (e / n) then `Float x
      else
        match gate with
        | Selected | Rejected -> `Float rest_value
        | _ -> `Float sentinel)
    reduced

(* The counts of [blocks] blocks: none, all, or one off and the others some or
   all of their rows. *)
type pattern = All_off | All_on | One_off

let pattern_counts ?(block = gate_block) blocks = function
  | All_off -> Array.make blocks 0
  | All_on -> Array.make blocks block
  | One_off ->
      Array.init blocks (fun b ->
          if b = 1 mod blocks then 0
          else if b mod 2 = 0 then block
          else min (block - 1) (23 + b))

let floats a = Array.map (fun x -> `Float x) a
let ints a = Array.map (fun n -> `Int (Bigint.of_int n)) a

(* [gated_run run gate shape ~reduced a b fl] checks the product [run] of [gate]
   over [a], poisoned for the counts [fl], and [b] against its reference
   [reduced]. *)
let gated_run ?block run gate (m, k, n) ~reduced a b fl =
  equal ~msg:"out" (array Dtypes.value)
    (gated_expected ?block gate fl n reduced)
    (List.assoc 0
       (run
          [
            (0, floats (Array.make (m * n) sentinel));
            (1, floats (poisoned ?block gate fl k a));
            (2, floats b);
            (3, ints fl);
          ]))

type gated_device = Host | Cuda

let renderer_on = function
  | Host -> Lazy.force host
  | Cuda -> snd (cuda_in_c ())

(* The rows of a block of a sum of [k] terms on [device]. A GPU's block holds a
   workgroup's rows, so that the gate is the same for its threads. The host has
   no workgroups, and a GPU's threads share no row of a sum of 2900 terms: there
   blocks of 16 rows keep the operands, which the runs copy, small. *)
let block_on device k =
  match device with Cuda when k < 2900 -> gate_block | Host | Cuda -> 16

(* The loops of the linear program [linear] whose bound selects between their
   trips and none. *)
let loops_under_gate linear =
  (* a bound may wait, through an after, for what the loop reads *)
  let rec bound u = if is After u then bound (Ops.nth u 0) else u in
  List.filter (fun u -> is Range u && is Where (bound (Ops.nth u 0))) linear

(* The run of a program of the kernel [k] on [device]. *)
let gated_runner device k =
  match device with
  | Host -> Run.on_host (Codegen.to_program k (Lazy.force host))
  | Cuda ->
      let d, r = cuda_in_c () in
      Run.on d (compiled_for r k)

let gated_n = 16

let gated_id (g, blocks, k) =
  Printf.sprintf "%s, %d blocks, k = %d" (gate_name g) blocks k

(* Each gate over several blocks, and a stored sum over one, for sums of [k]
   terms. On the host, 4 blocks of 16 rows: the heuristic upcasts the rows by 4,
   so that a lane group stays within a block, where 3 blocks are upcast by 3 and
   straddle them. Then at k = 256 and 2900 every gate but a gate per row, whose
   clause differs between a block's rows, bounds the loop. *)
let gated_shapes device =
  let blocks = match device with Host -> 4 | Cuda -> 3 in
  List.concat_map
    (fun k -> List.map (fun g -> (g, blocks, k)) gates @ [ (Stored, 1, k) ])
    [ 16; 17; 256; 2900 ]

let gated_kernel device dt (g, blocks, k) =
  let block = block_on device k in
  Gated.product ~block g ~dt (blocks * block, k, gated_n)

(* The programs of every row of [gated_shapes device], made by one call of
   to_programs on one domain, which compiles their sources in one run of the
   compiler where it can; to_program then finds each. *)
let gated_programs device dt =
  lazy
    (let ren = renderer_on device in
     match
       Setting.context
         [ B (Setting.parallel, 1) ]
         (fun () ->
           Codegen.to_programs
             (List.map
                (fun s -> (gated_kernel device dt s, ren))
                (gated_shapes device)))
     with
     | () -> ()
     | exception Renderer.Compiler.Compile_error m
       when String.includes ~affix:"cannot open source file" m ->
         skip ~reason:("a header is missing, set CUDA_PATH: " ^ m) ())

let host_float32 = gated_programs Host Float32
let cuda_float32 = gated_programs Cuda Float32
let cuda_bfloat16 = gated_programs Cuda Bfloat16

let equals_reference device dt made ((g, blocks, k) as s) =
  Lazy.force made;
  let block = block_on device k in
  let shape = (blocks * block, k, gated_n) in
  let a, b = operands shape in
  let reduced = reduced (reduce_of g) shape a b in
  let kernel = gated_kernel device dt s in
  let run = gated_runner device kernel in
  if device = Cuda && k >= 256 then begin
    let linear = Ops.src (Ops.nth (compiled_for (renderer_on Cuda) kernel) 1) in
    (* A maximum of 256 is shared by 16 threads, whose 16 terms each run in no
       loop. *)
    let is_written_out = k = 256 && reduce_of g = Max in
    equal ~msg:"loops bounded by the gate" int
      (if is_written_out then 0 else 1)
      (List.length (loops_under_gate linear))
  end;
  List.iter
    (fun p ->
      gated_run ~block run g shape ~reduced a b (pattern_counts ~block blocks p))
    [ All_off; All_on; One_off ]

(* Counts of 8 blocks, each off, on, or on for some rows; every block off, and
   every block on, a sixth of the draws each. *)
let counts_gen =
  let block =
    Gen.frequency
      [
        (1, Gen.constant 0);
        (1, Gen.constant gate_block);
        (1, Gen.int_range 1 (gate_block - 1));
      ]
  in
  let print ppf fl =
    Format.fprintf ppf "[%s]"
      (String.concat "; " (Array.to_list (Array.map string_of_int fl)))
  in
  Gen.with_pp print
    (Gen.frequency
       [
         (1, Gen.constant (Array.make 8 0));
         (1, Gen.constant (Array.make 8 gate_block));
         (4, Gen.array ~size:(Gen.constant 8) block);
       ])

let gate_gen =
  Gen.of_list ~pp:(fun ppf g -> Format.pp_print_string ppf (gate_name g)) gates

(* Every block off and every block on, drawn a sixth of the time each. *)
let counts_examples =
  [ (Stored, Array.make 8 0); (Maximum, Array.make 8 gate_block) ]

let random_counts device dt (gate, fl) =
  cover "every block off" (Array.for_all (( = ) 0) fl);
  cover "every block on" (Array.for_all (( <> ) 0) fl);
  cover "some blocks off and some on"
    (Array.exists (( = ) 0) fl && Array.exists (( <> ) 0) fl);
  let shape = (8 * gate_block, 64, gated_n) in
  let a, b = operands shape in
  let reduced = reduced (reduce_of gate) shape a b in
  gated_run
    (gated_runner device (Gated.product gate ~dt shape))
    gate shape ~reduced a b fl

(* Two sums over one loop, one gated: neither changes the other. *)
let shared_sums device =
  let m, k, n = (3 * gate_block, 64, gated_n) in
  let fl = pattern_counts 3 One_off in
  let a = nonzero 1 (m * k) in
  let b = Array.map Float.of_int (small_integers 2 (k * n)) in
  let b2 = Array.map Float.of_int (small_integers 3 (k * n)) in
  let out =
    gated_runner device
      (Gated.shared (m, k, n))
      [
        (0, floats (Array.make (m * n) sentinel));
        (1, floats a);
        (2, floats b);
        (3, ints fl);
        (5, floats b2);
      ]
  in
  equal ~msg:"gated" (array Dtypes.value)
    (gated_expected Stored fl n (reduced Add (m, k, n) a b))
    (List.assoc 0 out);
  equal ~msg:"ungated" (array Dtypes.value)
    (floats (reduced Add (m, k, n) a b2))
    (List.assoc 4 out)

(* The rows from [h] of a product whose loads the same condition gates, on the
   host. *)
let some_rows_shape = (3 * gate_block, 64, gated_n)

let some_rows side h =
  let ((m, k, n) as shape) = some_rows_shape in
  let a = nonzero 6 (m * k) and b = nonzero 7 (k * n) in
  let holds row = match side with `First -> row < h | `Last -> row >= h in
  let expected =
    Array.mapi
      (fun e x -> `Float (if holds (e / n) then x else rest_value))
      (reduced Add shape a b)
  in
  equal (array Dtypes.value) expected
    (List.assoc 0
       (gated_runner Host
          (Gated.some_rows side h shape)
          [ (1, floats a); (2, floats b) ]))

(* A loop is one loop: lowering leaves one range of each identity. *)
let one_loop_each (_, r) =
  let prg =
    let k = Gated.some_rows `First 100 some_rows_shape in
    let r = r () in
    Codegen.compile (Codegen.linearize k r) r
  in
  let identities =
    List.filter_map
      (fun u -> if is Range u then Some (Ops.axis_id u) else None)
      (Ops.src (Ops.nth prg 1))
  in
  equal
    (list (list int))
    (List.sort_uniq compare identities)
    (List.sort compare identities)

let group_opt top = Opt.Split { axis = 1; amount = 16; target = Local; top }

(* A gated matrix-vector product whose sum a workgroup's threads share. *)
let grouped_sum opts_to_apply =
  let m, k = (3 * gate_block, 256) in
  let fl = pattern_counts 3 One_off in
  let a = nonzero 4 (m * k) in
  let x = Array.map Float.of_int (small_integers 5 k) in
  let out =
    gated_runner Cuda
      (Gated.matvec ?opts_to_apply (m, k))
      [
        (0, floats (Array.make m sentinel));
        (1, floats (poisoned Stored fl k a));
        (2, floats x);
        (3, ints fl);
      ]
  in
  equal (array Dtypes.value)
    (gated_expected Stored fl 1 (reduced Add (m, k, 1) a x))
    (List.assoc 0 out)

(* The sum of 4096 float32 that 32 threads share. Each adds the values 32 apart
   from its own, 32 lanes a trip: the lanes in order, then to its running sum.
   One thread then adds the 32 sums in order. The terms have both signs, so that
   they cancel and orders round apart. *)
let grouped_order () =
  let n = 4096 and threads = 32 and lanes = 32 in
  let j = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let param slot size = Shape.param ~shape:[ Int size ] slot Dtype.Float32 in
  let sum = Ops.reduce (Ops.index (param 1 n) [ j ]) Op.Add [ j ] in
  let store = Ops.store (Ops.index (param 0 1) [ Ops.int 0 ]) sum in
  let k = Ops.sink ~kernel:(Ops.kernel_info ()) [ store ] in
  let to_f32 v = Int32.float_of_bits (Int32.bits_of_float v) in
  let state = Random.State.make [| 11 |] in
  let x = Array.init n (fun _ -> to_f32 (Random.State.float state 2. -. 1.)) in
  let add a b = to_f32 (a +. b) in
  let added n f = List.fold_left add 0. (List.init n f) in
  let of_thread lanes t =
    let trip i lane = x.((((i * lanes) + lane) * threads) + t) in
    added (n / threads / lanes) (fun i -> added lanes (trip i))
  in
  let expected = added threads (of_thread lanes) in
  not_equal ~msg:"a lane a trip gives another sum" Dtypes.value
    (`Float expected)
    (`Float (added threads (of_thread 1)));
  let out = gated_runner Cuda k [ (0, floats [| 0. |]); (1, floats x) ] in
  equal (array Dtypes.value) (floats [| expected |]) (List.assoc 0 out)

(* The lowered program of [k] for the renderer [r]: its loops whose bound
   selects between their trips and none, its matrix multiply-accumulates, and
   its source. *)
let gated_loops r k =
  let prg = Codegen.compile (Codegen.linearize k r) r in
  let linear = Ops.src (Ops.nth prg 1) in
  (loops_under_gate linear, List.filter (is Wmma) linear, source prg)

(* Whether a [for] of the source [src] runs to a bound the source selects
   between a count and none, as [int alu3 = ((val6==0)?0:64);]. *)
let selected_bound src =
  let lines = String.split_on_char '\n' src in
  let name c = c = '_' || Char.Ascii.is_alphanum c in
  let bound line =
    match String.index_opt line '<' with
    | Some at when String.includes ~affix:"for (" line ->
        let rest = String.sub line (at + 1) (String.length line - at - 1) in
        let b = String.trim (List.hd (String.split_on_char ';' rest)) in
        if b <> "" && String.for_all name b && not (Char.Ascii.is_digit b.[0])
        then Some b
        else None
    | _ -> None
  in
  let selects b l =
    String.includes ~affix:(" " ^ b ^ " = (") l && String.contains l '?'
  in
  List.exists
    (fun b -> List.exists (selects b) lines)
    (List.filter_map bound lines)

let bounded_loop (_, r, k, cores) =
  let gated, wmmas, src = gated_loops (r ()) (k ()) in
  if cores then less ~msg:"tensor cores" int ~than:(List.length wmmas) 0;
  equal ~msg:"loops bounded by the gate" int 1 (List.length gated);
  satisfies ~claim:"a loop's bound in the source is selected" string
    selected_bound src

let unbounded_loop (_, r, k) =
  let gated, _, src = gated_loops (r ()) (k ()) in
  equal ~msg:"loops bounded by the gate" int 0 (List.length gated);
  satisfies ~claim:"no loop's bound in the source is selected" string
    (fun src -> not (selected_bound src))
    src

(* A bfloat16 product a staged tensor core takes, as rune's kernels read their
   operands, gated by blocks of [staged_block] rows: a staged core's workgroup
   of 128 rows takes a block whole, so its loop, which holds the staging's
   barriers, gets the gate. *)
let staged_block = 128

let staged_product (m, k, n) =
  let open Ops.O in
  let param slot size dt = Shape.param ~shape:[ Int size ] slot dt in
  let out = param 0 Stdlib.(m * n) Float32
  and a = param 1 Stdlib.(m * k) Bfloat16
  and b = param 2 Stdlib.(k * n) Bfloat16
  and fl = param 3 Stdlib.(m / staged_block) Int32 in
  let i = Ops.range ~axis_type:Weak (Int m) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let kk = Ops.range ~axis_type:Weak (Int k) [ 0 ] in
  let at x idx = Ops.cast (Ops.index x [ idx ]) Float32 in
  let sum =
    Ops.reduce (at a ((i * int k) + kk) * at b ((kk * int n) + j)) Add [ kk ]
  in
  let flag = Ops.index fl [ i // int staged_block ] in
  let v =
    Ops.where
      (flag <> Ops.int ~dtype:Int32 0)
      sum
      (Shape.const_like sum `Invalid)
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int n) + j ]) v) [ i; j ] ]

(* Whether a barrier of the linear program [linear] runs inside the loop [r]:
   between [r] and the end that closes it. *)
let barrier_inside linear r =
  let at u = Option.get (List.find_index (fun x -> x == u) linear) in
  let ends =
    List.filter (fun u -> is End u && List.memq r (Ops.src u)) linear
  in
  List.exists
    (fun e ->
      List.exists (fun u -> is Barrier u && at u > at r && at u < at e) linear)
    ends

let staged_shape = (16 * staged_block, 256, 256)

(* The operands of [staged_product] and their product, made once for the three
   patterns. *)
let staged_operands =
  lazy
    (let a = nonzero 8 (16 * staged_block * 256)
     and b = nonzero 9 (256 * 256) in
     (a, b, reduced Add staged_shape a b))

let staged_on_cuda pattern =
  let d, r = cuda_in_c () in
  let ((m, _, n) as shape) = staged_shape in
  let blocks = m / staged_block in
  let prg = compiled_for r (staged_product shape) in
  let linear = Ops.src (Ops.nth prg 1) in
  let gated = loops_under_gate linear in
  less ~msg:"tensor cores" int
    ~than:(List.length (List.filter (is Wmma) linear))
    0;
  equal ~msg:"loops bounded by the gate" int 1 (List.length gated);
  satisfies ~claim:"a barrier runs in the bounded loop" Uops.uop
    (barrier_inside linear) (List.hd gated);
  let counts =
    match pattern with
    | All_off -> Array.make blocks 0
    | All_on -> Array.make blocks 1
    | One_off -> Array.init blocks (fun b -> if b = 1 then 0 else 1)
  in
  let a, b, product = Lazy.force staged_operands in
  let expected =
    Array.init (m * n) (fun e ->
        `Float
          (if counts.(e / n / staged_block) = 0 then sentinel else product.(e)))
  in
  equal (array Dtypes.value) expected
    (List.assoc 0
       (Run.on d prg
          [
            (0, floats (Array.make (m * n) sentinel));
            (1, floats a);
            (2, floats b);
            (3, ints counts);
          ]))

let host_renderer () = Lazy.force host_uncompiled

(* A gated sum of 2880 terms a row, on the host: the gate bounds its loop [where
   (fl <> 0, n, 0)], whose trips no literal states, and the sum still runs in
   blocks of at most 256 terms, the gate bounding the blocks' loop. *)
let gated_blocks () =
  let r = host_renderer () in
  let k = Gated.product Stored ~dt:Float32 (4 * gate_block, 2880, gated_n) in
  let sink = Codegen.blocked_sums k r in
  let ranges = List.filter (is Range) (Ops.toposort ~calls:Skip sink) in
  let bounded u = is Where (Ops.nth u 0) in
  let blocks = blocks_of sink in
  equal ~msg:"sums left in one chain" (list Uops.uop) []
    (Codegen.unblocked r sink);
  equal ~msg:"blocks of the sum" int 1 (List.length blocks);
  equal ~msg:"the blocks' loop is the gated one" (list Uops.uop)
    (List.map fst blocks)
    (List.filter bounded ranges)

(* A sum over 900 terms or 300, as a flag it reads selects: its trips are
   neither a literal nor a gate's, so it keeps one running sum, which
   [unblocked] leaves out as stated. *)
let selected_trips () =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 1 ] 0 Float32
  and a = Shape.param ~shape:[ Int 900 ] 1 Float32
  and flag = Shape.param ~shape:[ Int 1 ] 2 Int32 in
  let on = Ops.index flag [ int 0 ] <> Ops.int ~dtype:Int32 0 in
  let r =
    Ops.range ~axis_type:Weak (Sym (Ops.where on (int 900) (int 300))) [ 0 ]
  in
  let sum = Ops.reduce (Ops.index a [ r ]) Add [ r ] in
  let k =
    Ops.sink ~kernel:(Ops.kernel_info ())
      [ Ops.store (Ops.index out [ int 0 ]) sum ]
  in
  let ren = host_renderer () in
  let sink = Codegen.blocked_sums k ren in
  equal ~msg:"blocks" (list (pair Uops.uop Uops.uop)) [] (blocks_of sink);
  equal ~msg:"unblocked" (list Uops.uop) [] (Codegen.unblocked ren sink)

(* A reduction shared by [threads] threads whose share ends inside a trip of
   [lanes]: [trips] whole ones, then [rest] terms, padded to a trip. *)
type short_share = {
  form : [ `Sum | `Products | `Product | `Greatest ];
  threads : int;
  lanes : int;
  trips : int;
  rest : int;
  seed : int;
}

let form_name = function
  | `Sum -> "a sum"
  | `Products -> "a sum of products"
  | `Product -> "a product"
  | `Greatest -> "a maximum"

let short_shares =
  let pp ppf { form; threads; lanes; trips; rest; seed } =
    Format.fprintf ppf "%s, %d threads of %d trips of %d and %d, seed %d"
      (form_name form) threads trips lanes rest seed
  in
  Gen.with_pp pp
    (let open Gen in
     let* lanes = of_list [ 2; 8; 19; 32 ] in
     let+ form = of_list [ `Sum; `Products; `Product; `Greatest ]
     and+ threads = of_list [ 2; 16; 32 ]
     and+ trips = int_range 1 4
     and+ rest = int_range 1 (lanes - 1)
     and+ seed = int_range 0 0xffff in
     { form; threads; lanes; trips; rest; seed })

(* Each form at the most lanes a share takes. *)
let short_shares_at_most =
  List.map
    (fun form ->
      { form; threads = 32; lanes = 32; trips = 2; rest = 25; seed = 0 })
    [ `Sum; `Products; `Product; `Greatest ]

let short_share_rows = 3

let short_share_reduce = function
  | `Sum | `Products -> (Op.Add, Dtype.Float32)
  | `Product -> (Op.Mul, Dtype.Int32)
  | `Greatest -> (Op.Max, Dtype.Float32)

(* The reductions of [short_share_rows] rows, padded and split so. *)
let short_share_kernel { form; threads; lanes; trips; rest; _ } =
  let n = threads * ((trips * lanes) + rest) in
  let op, dt = short_share_reduce form in
  let param slot size = Shape.param ~shape:[ Int size ] slot dt in
  let i = Ops.range ~axis_type:Weak (Int short_share_rows) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
  let v =
    Ops.index (param 1 (short_share_rows * n)) [ Ops.O.((i * int n) + j) ]
  in
  let v = if form = `Products then Ops.O.(v * v) else v in
  let split amount target axis =
    Opt.Split { axis; amount; target; top = false }
  in
  let opts_to_apply =
    [
      split threads Local 1;
      Opt.Padto { axis = 2; amount = lanes };
      split lanes Upcast 2;
    ]
  in
  let out = Ops.index (param 0 short_share_rows) [ i ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store out (Ops.reduce v op [ j ])) [ i ] ]

(* A padded lane loads nothing past the terms. *)
let short_share_loads s =
  equal (list string) []
    (strays (Codegen.full_rewrite_to_sink (short_share_kernel s) sm_89))

(* Each term counts: a sum's are at least 1, a product's at least 3 and a
   maximum's at most -1, so that a padded lane that gives anything but the
   operation's identity shows. Sums and maxima are exact in float32, and an
   int32 product wraps the same in any order. *)
let share_ending_inside_a_trip s =
  let n = s.threads * ((s.trips * s.lanes) + s.rest) in
  let st = Random.State.make [| s.seed |] in
  let terms =
    Array.init (short_share_rows * n) (fun _ -> 1 + Random.State.int st 4)
  in
  let x, term =
    match s.form with
    | `Sum -> (terms, Fun.id)
    | `Products -> (terms, fun v -> v * v)
    | `Product -> (Array.map (fun v -> (2 * v) + 1) terms, Fun.id)
    | `Greatest -> (Array.map Int.neg terms, Fun.id)
  in
  let op, dt = short_share_reduce s.form in
  let stored a =
    if dt = Dtype.Int32 then ints a else floats (Array.map Float.of_int a)
  in
  let reduced i =
    let wrapped v = Int32.to_int (Int32.of_int v) in
    let combine a v =
      match op with Op.Add -> a + v | Op.Mul -> wrapped (a * v) | _ -> max a v
    in
    let row = Array.map term (Array.sub x (i * n) n) in
    Array.fold_left combine row.(0) (Array.sub row 1 (n - 1))
  in
  let out = gated_runner Cuda (short_share_kernel s) [ (1, stored x) ] in
  equal (array Dtypes.value)
    (stored (Array.init short_share_rows reduced))
    (List.assoc 0 out)

let grouped_sums =
  group "reductions that a group's threads share"
    [
      test "on CUDA, each adds a trip's lanes, then the trips" grouped_order;
      prop ~count:20 ~examples:short_shares_at_most
        "a share that ends inside a trip loads its terms alone" short_shares
        short_share_loads;
      prop ~count:20 ~examples:short_shares_at_most
        "on CUDA, a share that ends inside a trip reduces its terms alone"
        short_shares share_ending_inside_a_trip;
    ]

let reduces_under_gates =
  group "reduces under a uniform gate"
    [
      cases
        "on the host, equal the reference with every block off, every block \
         on, and one off"
        ~id:gated_id (gated_shapes Host)
        (equals_reference Host Float32 host_float32);
      cases
        "on CUDA, equal the reference with every block off, every block on, \
         and one off"
        ~id:(fun (dt, s) -> Format.asprintf "%a, %s" Dtype.pp dt (gated_id s))
        (List.concat_map
           (fun dt -> List.map (fun s -> (dt, s)) (gated_shapes Cuda))
           [ Dtype.Float32; Dtype.Bfloat16 ])
        (fun (dt, s) ->
          equals_reference Cuda dt
            (if Dtype.equal dt Float32 then cuda_float32 else cuda_bfloat16)
            s);
      cases
        "a product a staged core takes, its barriers in the bounded loop, \
         equals the reference on CUDA with"
        ~id:(function
          | All_off -> "every block off"
          | All_on -> "every block on"
          | One_off -> "one block off")
        [ All_off; All_on; One_off ]
        staged_on_cuda;
      prop ~count:30 ~examples:counts_examples
        "on the host, equal the reference for any counts"
        (Gen.pair gate_gen counts_gen)
        (random_counts Host Float32);
      prop ~count:30 ~examples:counts_examples
        "on CUDA, equal the reference for any counts"
        (Gen.pair gate_gen counts_gen)
        (random_counts Cuda Dtype.Bfloat16);
      cases "two sums over one loop, one gated, are each the reference, on"
        ~id:(function Host -> "the host" | Cuda -> "CUDA")
        [ Host; Cuda ] shared_sums;
      cases
        "a sum gated by a clause its loads are gated by too, on the host, is \
         the reference from"
        ~id:(Printf.sprintf "row %d") [ 0; 1; 100; 191; 192 ] (some_rows `Last);
      cases
        "a sum gated by a clause its loads are gated by too, holding before \
         the row, on the host, is the reference to"
        ~id:(Printf.sprintf "row %d") [ 0; 1; 100; 191; 192 ] (some_rows `First);
      cases "a loop the gate of its loads bounds stays one loop, for" ~id:fst
        [
          ("the host", host_renderer);
          ("Metal", fun () -> metal ());
          ("CUDA", fun () -> sm_89);
          ("HIP", fun () -> renderer_for (target "AMD" "HIP" "gfx1100"));
        ]
        one_loop_each;
      cases "a sum a workgroup's threads share is the reference, on CUDA, with"
        ~id:(function
          | None -> "the hand-coded optimisations"
          | Some [ Opt.Split { top = true; _ } ] -> "a group from the top"
          | Some _ -> "a group")
        [ None; Some [ group_opt false ]; Some [ group_opt true ] ]
        grouped_sum;
      cases "runs its serial loop only where the gate holds, for"
        ~id:(fun (n, _, _, _) -> n)
        [
          ( "the host, a stored sum",
            host_renderer,
            (fun () ->
              Gated.product Stored ~dt:Float32 (4 * gate_block, 256, 256)),
            false );
          ( "the host, a gated maximum",
            host_renderer,
            (fun () ->
              Gated.product Maximum ~dt:Float32 (4 * gate_block, 256, 64)),
            false );
          ( "the host, a long product gated by blocks of rows",
            host_renderer,
            (fun () ->
              Gated.product Stored ~dt:Float32 (4 * gate_block, 2048, 256)),
            false );
          ( "the host, a long product gated whole",
            host_renderer,
            (fun () ->
              let rows = 4 * gate_block in
              Gated.product Selected ~block:rows ~dt:Float32 (rows, 2048, 256)),
            false );
          ( "CUDA, a bfloat16 product on a tensor core",
            (fun () -> sm_89),
            (fun () ->
              Gated.product Stored ~dt:Bfloat16 (8 * gate_block, 256, 256)),
            true );
          ( "CUDA, the uniform clause of a gate per row",
            (fun () -> sm_89),
            (fun () ->
              Gated.product Per_row ~dt:Bfloat16 (8 * gate_block, 256, 256)),
            true );
        ]
        bounded_loop;
      test
        "a sum of 2880 terms a row runs in blocks, the gate bounding their loop"
        gated_blocks;
      test "a sum over trips selected between two counts keeps one running sum"
        selected_trips;
      test "a sum of 2900 terms, its last block short, reads within its buffers"
        (fun () ->
          let k = Gated.product Stored ~dt:Float32 (gate_block, 2900, 4) in
          short_block (k, host_renderer ()));
      cases "keeps its serial loop whole, for"
        ~id:(fun (n, _, _) -> n)
        [
          ( "two sums over it",
            host_renderer,
            fun () -> Gated.shared (3 * gate_block, 256, gated_n) );
          ( "a gate that varies between a workgroup's threads",
            (fun () -> sm_89),
            fun () ->
              let threads =
                Opt.Split
                  {
                    axis = 0;
                    amount = 2 * gate_block;
                    target = Local;
                    top = false;
                  }
              in
              Gated.product ~opts_to_apply:[ threads ] Stored ~dt:Float32
                (2 * gate_block, 256, gated_n) );
        ]
        unbounded_loop;
    ]

(* Kernels of few trips

   [out[i, j]] is a reduce over [k] of [a[i, k] * b[k, j]], under a gate on
   [fl[i]] or none: products of [m] by [k] by [n], each of which may be 0 or 1,
   so that a reduce runs no trip or one, and a buffer may hold no element, its
   ranges and indices in the weak integer or in [Int32]. The values are
   {!nonzero}: the sign of a sum of zeros is left open. *)

type few = {
  shape : int * int * int;
  index : Dtype.t;
  rop : Op.t;
  gate : gate option;
  heuristic : bool;
}

let few_kernel { shape = m, k, n; index; rop; gate; heuristic } =
  let open Ops.O in
  let int n = Ops.int ~dtype:index n in
  let param slot size = Shape.param ~shape:[ Int size ] slot Float32 in
  let out = param 0 Stdlib.(m * n)
  and a = param 1 Stdlib.(m * k)
  and b = param 2 Stdlib.(k * n)
  and fl = Shape.param ~shape:[ Int m ] 3 Int32 in
  let range size axis =
    Ops.range ~axis_type:Weak ~dtype:index (Int size) [ axis ]
  in
  let i = range m 0 and j = range n 1 and kk = range k 2 in
  let ld buf at = Ops.load (Ops.index buf [ at ]) [] in
  let x = ld a ((i * int k) + kk) * ld b ((kk * int n) + j) in
  let r = Ops.reduce x rop [ kk ] in
  let on = ld fl i <> Ops.int ~dtype:Int32 0 in
  let v =
    match gate with
    | None -> r
    | Some Selected -> Ops.where on r (Ops.float ~dtype:Float32 rest_value)
    | Some _ -> Ops.where on r (Shape.const_like r `Invalid)
  in
  let store = Ops.store (Ops.index out [ (i * int n) + j ]) v in
  let opts_to_apply = if heuristic then None else Some [] in
  Ops.sink
    ~kernel:(Ops.kernel_info ?opts_to_apply ())
    [ Ops.end_ store [ i; j ] ]

let few_gen =
  let open Gen in
  let size = of_list ~pp:Format.pp_print_int [ 0; 1; 2; 4; 8 ] in
  let trips = of_list ~pp:Format.pp_print_int [ 0; 1; 2; 3; 16 ] in
  let rop = of_list Op.[ Add; Max; Mul ] in
  let gate = of_list [ None; Some Stored; Some Selected ] in
  let index = of_list Dtype.[ Weak_int; Int32 ] in
  let pp ppf { shape = m, k, n; index; rop; gate; heuristic } =
    Format.fprintf ppf "%d by %d by %d in %a, %a, %s, %s" m k n Dtype.pp index
      Op.pp rop
      (match gate with None -> "ungated" | Some g -> gate_name g)
      (if heuristic then "the heuristic" else "no optimisation")
  in
  with_pp pp
    (let+ m = size
     and+ k = trips
     and+ n = size
     and+ index = index
     and+ rop = rop
     and+ gate = gate
     and+ heuristic = bool in
     { shape = (m, k, n); index; rop; gate; heuristic })

(* What [few_kernel f] writes, evaluated node by node over [buffers], on [out]
   filled with {!sentinel}. *)
let few_expected f buffers =
  let m, _, n = f.shape in
  let out = Array.make (m * n) (`Float sentinel) in
  List.iter
    (fun (slot, e, v) -> if slot = 0 then out.(e) <- v)
    (Interpreter.writes ~buffers (few_kernel f));
  out

let few_trips device f =
  let m, k, n = f.shape in
  cover "a reduce of no trip" (k = 0);
  cover "a reduce of one trip" (k = 1);
  cover "a buffer of no element" (m = 0 || n = 0 || k = 0);
  cover "a gated product" (Option.is_some f.gate);
  cover "a typed index" (not (Dtype.equal f.index Dtype.Weak_int));
  let buffers =
    [
      (1, floats (nonzero 1 (m * k)));
      (2, floats (nonzero 2 (k * n)));
      (3, ints (Array.init m (fun i -> i mod 2)));
    ]
  in
  let run = gated_runner device (few_kernel f) in
  let out = run ((0, floats (Array.make (m * n) sentinel)) :: buffers) in
  (* A program leaves out a buffer that holds no element. *)
  equal (array Dtypes.value) (few_expected f buffers)
    (Option.value (List.assoc_opt 0 out) ~default:[||])

(* The examples reach every cover; the draws add new kernels each run. Drawn
   alone, 32 cases miss a reduce of no trip or of one trip with odds 8e-4, a
   buffer of no element 5e-10 and a typed index 2e-10. *)
let few_examples =
  [
    {
      shape = (2, 0, 2);
      index = Int32;
      rop = Add;
      gate = Some Stored;
      heuristic = false;
    };
    {
      shape = (2, 1, 4);
      index = Weak_int;
      rop = Max;
      gate = None;
      heuristic = true;
    };
  ]

let few_trips_tests =
  group "kernels of few trips"
    [
      prop ~count:32 ~examples:few_examples
        "on the host, write what they compute node by node" few_gen
        (few_trips Host);
      prop ~count:32 ~examples:few_examples
        "on CUDA, write what they compute node by node" few_gen (few_trips Cuda);
    ]

(* Reductions over a variable size

   A kernel reduces [x], of [hi] floats, over a range whose size is a variable
   [n] from 0 to [hi]: over [x.(k)] for each [k] below [n], or over [x.(k / 2)],
   whose index the range's bounds fold to 0 when [hi] is 1, so that the reduced
   value then ignores the range. [x.(0)] is an infinity. *)

type index = Each | Halved

let reduction_by_size rop index hi =
  let out = Shape.param ~shape:[ Int 1 ] 0 Float32 in
  let x = Shape.param ~shape:[ Int hi ] 1 Float32 in
  let n = Ops.variable "n" (`Int Bigint.zero) (`Int (Bigint.of_int hi)) in
  let r = Ops.range ~axis_type:Weak (Sym n) [ 0 ] in
  let at = match index with Each -> r | Halved -> Ops.O.(r // int 2) in
  let reduced = Ops.reduce (Ops.index x [ at ]) rop [ r ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.store (Ops.index out [ Ops.int 0 ]) reduced ]

(* The reduction from its identity, as Tolk.Op.Reduce defines it. *)
let reduced_by_size rop index x n =
  let identity, f =
    match rop with
    | Op.Add -> (0., ( +. ))
    | _ -> (Float.neg_infinity, Float.max)
  in
  let at k = match index with Each -> k | Halved -> k / 2 in
  List.fold_left (fun acc k -> f acc x.(at k)) identity (List.init n Fun.id)

let reduces_by_size (rop, index, hi) =
  let x =
    Array.init hi (fun j ->
        if j = 0 then Float.infinity else 1. +. float_of_int j)
  in
  let prg =
    Codegen.to_program (reduction_by_size rop index hi) (Lazy.force host)
  in
  let run n =
    let inputs = [ (1, Array.map (fun f -> `Float f) x) ] in
    List.assoc 0 (Run.on_host ~vars:[ ("n", n) ] prg inputs)
  in
  List.iter
    (fun n ->
      equal
        ~msg:(Printf.sprintf "at n = %d" n)
        (array Dtypes.value)
        [| `Float (reduced_by_size rop index x n) |]
        (run n))
    (List.init (hi + 1) Fun.id)

(* The int32 maximum of [2 k] for [k] below a variable [n] of at most [hi]: a
   factor that ignores the range moves out of the maximum. *)
let max_of_a_product hi =
  let out = Shape.param ~shape:[ Int 1 ] 0 Int32 in
  let n = Ops.variable "n" (`Int Bigint.zero) (`Int (Bigint.of_int hi)) in
  let r = Ops.range ~axis_type:Weak (Sym n) [ 0 ] in
  let doubled = Ops.O.(Ops.cast r Int32 * Ops.int ~dtype:Int32 2) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.store (Ops.index out [ Ops.int 0 ]) (Ops.reduce doubled Op.Max [ r ]);
    ]

let maximum_of_a_product hi =
  let prg = Codegen.to_program (max_of_a_product hi) (Lazy.force host) in
  let at n =
    if n = 0 then `Int (Bigint.of_int32 Int32.min_int)
    else `Int (Bigint.of_int (2 * (n - 1)))
  in
  List.iter
    (fun n ->
      equal
        ~msg:(Printf.sprintf "at n = %d" n)
        (array Dtypes.value)
        [| at n |]
        (List.assoc 0 (Run.on_host ~vars:[ ("n", n) ] prg [])))
    (List.init (hi + 1) Fun.id)

let variable_sizes =
  let name (rop, index, hi) =
    Format.asprintf "%a of x.(%s) below n <= %d" Op.pp rop
      (match index with Each -> "k" | Halved -> "k / 2")
      hi
  in
  group "reductions over a variable size"
    [
      cases "are their identity where the size is 0, and reduce elsewhere"
        ~id:name
        (List.concat_map
           (fun rop ->
             List.concat_map
               (fun index -> List.map (fun hi -> (rop, index, hi)) [ 1; 3 ])
               [ Each; Halved ])
           [ Op.Add; Op.Max ])
        reduces_by_size;
      cases "a maximum of a product is the identity where the size is 0"
        ~id:(Printf.sprintf "n <= %d") [ 1; 3 ] maximum_of_a_product;
    ]

(* Multiply-adds

   A sum adds each product of its source into its running sum as one
   multiply-add, rounded once, in the order it adds them unfused; every other
   product and sum rounds as written. The two products below are -(1 + 2^-11)
   and (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24, added in that order: the second,
   fused, keeps the 2^-24 that rounding the product alone would lose. *)

(* The contents of a buffer of floats, and of one of integers. *)
let float_values xs = Array.map (fun x -> `Float x) xs
let int_values l = Array.of_list (List.map (fun n -> `Int (Bigint.of_int n)) l)

(* The integers [0] to [n - 1]. *)
let iota_values n = Array.init n (fun i -> `Int (Bigint.of_int i))

(* The host programs of [kernels], made in one run of the host's compiler on the
   calling domain and kept, so that a table's rows find theirs made: one
   compiler start for a table, where each row would start one. *)
let compiled_together kernels =
  Setting.context
    [ B (Setting.parallel, 0) ]
    (fun () ->
      Codegen.to_programs (List.map (fun k -> (k, Lazy.force host)) kernels))

(* A table over [rows] whose programs, [kernels] of each row, are made together
   at its first row. *)
let compiled_table kernels rows check =
  (* A kernel the batch cannot make is made again by its row's check, which then
     fails that row alone, with its own error. *)
  let made =
    lazy
      (try compiled_together (List.concat_map kernels rows)
       with
       | Invalid_argument _ | Failure _ | Renderer.Compiler.Compile_error _ ->
         ())
  in
  fun row ->
    Lazy.force made;
    check row

let integer_types =
  Dtype.[ Int8; Int16; Int32; Int64; Uint8; Uint16; Uint32; Uint64 ]

let dot n =
  let out = Shape.param ~shape:[ Int 1 ] 0 Float32 in
  let a = Shape.param ~shape:[ Int n ] 1 Float32 in
  let b = Shape.param ~shape:[ Int n ] 2 Float32 in
  let r = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let sum =
    Ops.reduce (Ops.mul (Ops.index a [ r ]) (Ops.index b [ r ])) Op.Add [ r ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.store (Ops.index out [ Ops.int 0 ]) sum ]

(* [out[i] = finish (sum_k a[i, k] * b[k])] in [dt] for [i] below [rows] and [k]
   below [n], with [i] upcast by 4 and [k] unrolled by 4: the reduce sums a view
   of its products, its unrolled lanes first. *)
let matvec ?(dt = Dtype.Float32) ?(finish = Fun.id) ~rows n =
  let out = Shape.param ~shape:[ Int rows ] 0 dt in
  let a = Shape.param ~shape:[ Int (rows * n) ] 1 dt in
  let b = Shape.param ~shape:[ Int n ] 2 dt in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
  let k = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
  let a_ik = Ops.index a [ Ops.O.((i * Ops.int n) + k) ] in
  let sum = Ops.reduce (Ops.mul a_ik (Ops.index b [ k ])) Op.Add [ k ] in
  let split axis target = Opt.Split { axis; amount = 4; target; top = false } in
  Ops.sink
    ~kernel:
      (Ops.kernel_info ~opts_to_apply:[ split 0 Upcast; split 2 Upcast ] ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) (finish sum)) [ i ] ]

(* [out[i, j] = sum_k a[i, k] * b[k, j]] for [i] below 2, [j] below 4 and [k]
   below [n], both output axes upcast whole and [k] a loop: each trip adds one
   product into each running sum, the sums two runs of 4 lanes. *)
let tile n =
  let out = Shape.param ~shape:[ Int 8 ] 0 Float32 in
  let a = Shape.param ~shape:[ Int (2 * n) ] 1 Float32 in
  let b = Shape.param ~shape:[ Int (n * 4) ] 2 Float32 in
  let i = Ops.range ~axis_type:Weak (Int 2) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
  let k = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let open Ops.O in
  let product =
    Ops.index a [ (i * int n) + k ] * Ops.index b [ (k * int 4) + j ]
  in
  let sum = Ops.reduce product Op.Add [ k ] in
  let whole axis =
    Opt.Split { axis; amount = 0; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ whole 0; whole 0 ] ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int 4) + j ]) sum) [ i; j ] ]

(* [out[i] = sum_k 2^(e[i, k] - 127) * b[k]], the power decoded from the byte
   [e] by a bitcast of its bits, as an e8m0 scale is, for [i] below [rows]
   upcast by 4 and [k] unrolled by 4: a sum of products whose operand is decoded
   through a bitcast. *)
let decoded_matvec ~rows n =
  let out = Shape.param ~shape:[ Int rows ] 0 Float32 in
  let e = Shape.param ~shape:[ Int (rows * n) ] 1 Uint8 in
  let b = Shape.param ~shape:[ Int n ] 2 Float32 in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
  let k = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
  let open Ops.O in
  let bits = Ops.cast (Ops.index e [ (i * int n) + k ]) Uint32 in
  let power = Ops.bitcast (bits lsl Ops.int ~dtype:Uint32 23) Float32 in
  let sum = Ops.reduce (power * Ops.index b [ k ]) Op.Add [ k ] in
  let split axis target = Opt.Split { axis; amount = 4; target; top = false } in
  Ops.sink
    ~kernel:
      (Ops.kernel_info ~opts_to_apply:[ split 0 Upcast; split 2 Upcast ] ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) sum) [ i ] ]

(* The factors [a] and [b], the first [computed] of them a reciprocal, as a
   fused prologue computes one. The reciprocal of 0 is infinite: a padded step
   that multiplied it by a 0 would sum a NaN. *)
let factors ~computed a b =
  let factor at x = if computed > at then Ops.reciprocal x else x in
  (factor 0 a, factor 1 b)

(* [out[i] = sum_k a[i, k] * b[k]] for [i] below [rows] and [k] below [n], the
   first [computed] factors reciprocals ([factors]). *)
let producer_matvec ~computed ~opts ~rows n =
  let out = Shape.param ~shape:[ Int rows ] 0 Float32 in
  let a = Shape.param ~shape:[ Int (rows * n) ] 1 Float32 in
  let b = Shape.param ~shape:[ Int n ] 2 Float32 in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
  let k = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
  let a_ik = Ops.index a [ Ops.O.((i * Ops.int n) + k) ] in
  let x, y = factors ~computed a_ik (Ops.index b [ k ]) in
  let sum = Ops.reduce (Ops.mul x y) Op.Add [ k ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) sum) [ i ] ]

(* Floats of [dt], float32 or float64, of magnitudes up to [2^4], none zero, of
   as many significant bits as [dt] holds: products of them round, so that a
   multiply-add and a product rounded alone differ. *)
let nonzero_fractions ?(dt = Dtype.Float32) st size =
  let stored f =
    if Dtype.equal dt Float64 then f
    else Int32.float_of_bits (Int32.bits_of_float f)
  in
  Array.init size (fun _ ->
      let f = 1. -. Random.State.float st 1. in
      let f = if Random.State.bool st then f else -.f in
      stored (Float.ldexp f (Random.State.int st 9 - 4)))

(* A sum of products padded from [n] terms to a multiple of [amount] computes
   the bits of the same sum over its factors with zeros appended, its producers
   applied before: each padded step adds [+0] as a multiply-add, as an appended
   zero does. A GPU pads 514 terms again, to whole blocks. *)
let padded_appended ren run (computed, (n, amount), seed) =
  let rows = 8 and padded = (n + amount - 1) / amount * amount in
  let st = Random.State.make [| seed |] in
  let a = nonzero_fractions st (rows * n) and b = nonzero_fractions st n in
  let run k inputs =
    let prg = Codegen.to_program k ren in
    let as_floats (slot, x) = (slot, float_values x) in
    List.assoc 0 (run prg (List.map as_floats inputs))
  in
  let pad = [ Opt.Padto { axis = 1; amount } ] in
  let factor at x = if computed > at then 1. /. x else x in
  let appended_a =
    Array.init (rows * padded) (fun j ->
        let i = j / padded and k = j mod padded in
        if k < n then factor 0 a.((i * n) + k) else 0.)
  and appended_b =
    Array.init padded (fun k -> if k < n then factor 1 b.(k) else 0.)
  in
  let got =
    run (producer_matvec ~computed ~opts:pad ~rows n) [ (1, a); (2, b) ]
  in
  let infinite =
    List.filter
      (fun i ->
        match got.(i) with `Float f -> not (Float.is_finite f) | _ -> true)
      (List.init rows Fun.id)
  in
  equal ~msg:"rows not finite" (list int) [] infinite;
  equal (array Dtypes.value)
    (run
       (producer_matvec ~computed:0 ~opts:[] ~rows padded)
       [ (1, appended_a); (2, appended_b) ])
    got

let padded_gen =
  Gen.(
    triple (int_range 0 2)
      (of_list [ (37, 16); (513, 2) ])
      (int_range 0 0x3fffffff))

let padded_examples =
  [ (0, (37, 16), 1); (1, (513, 2), 2); (2, (37, 16), 3); (2, (513, 2), 4) ]

(* Where sums of products fuse: the hosts' renderers and the GPU's, by name,
   each with what runs its programs. *)
let fused_on =
  let on_host ren () = (Lazy.force ren, fun prg x -> Run.on_host prg x) in
  let on_card renderer () =
    let d, ren = on_cuda_by renderer in
    (ren, fun prg x -> Run.on d prg x)
  in
  [ ("by the host's renderer", on_host host); ("by Clang", on_host host_clang) ]
  @ List.map
      (fun r -> ("on CUDA, by the renderer " ^ r, on_card r))
      cuda_renderers

(* Sums of a source made of a product, and whether they fuse. *)
let sources_of_products =
  let sum ?(dt = Dtype.Float32) f =
    let n = 8 in
    let k = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
    let x slot = Ops.index (Shape.param ~shape:[ Int n ] slot dt) [ k ] in
    let gate = Ops.O.(k < Ops.int 5) in
    Ops.reduce (f gate (Ops.mul (x 1) (x 2))) Op.Add [ k ]
  in
  let against ?(first = false) zero g p =
    let zero = Ops.const ~dtype:(Ops.dtype p) (`Float zero) in
    if first then Ops.where g zero p else Ops.where g p zero
  in
  [
    ("a product", sum (fun _ p -> p), true);
    ("one gated", sum (against 0.), true);
    ("one gated on the other side", sum (against ~first:true 0.), true);
    ("one gated twice", sum (fun g p -> against 0. g (against 0. g p)), true);
    ( "one gated under a view",
      sum (fun g p -> Shape.reshape (against 0. g p) [ Int 1 ]),
      true );
    ("a stack of products", sum (fun _ p -> Shape.stack [ p; p ]), true);
    ( "a stack of a product and none",
      sum (fun g p -> Shape.stack [ p; against 1. g p ]),
      false );
    ("one gated against -0.", sum (against (-0.)), false);
    ("one gated against 1.", sum (against 1.), false);
    ("one of integers", sum ~dt:Int32 (fun _ p -> p), false);
    ("one of halves", sum ~dt:Float16 (fun _ p -> p), false);
    ( "one of doubles rounded to a float32",
      sum ~dt:Float64 (fun _ p -> Ops.cast p Float32),
      false );
  ]

(* A sum of products of any length, over a tile of its outputs

   [c = a b] of [shape], rows by columns, [trips * unroll] terms each, its sum
   unrolled by [unroll] and its outputs taken [tile] at a time, padded to whole
   tiles, its first [computed] factors reciprocals ([factors]). Every axis has
   two elements at least: one of one element is none of the kernel's. *)
type tiled = {
  dt : Dtype.t;
  computed : int;
  trips : int;
  unroll : int;
  shape : int * int;
  tile : int * int;
}

let tiled_product ?flags t =
  let { dt; computed; trips; unroll; shape = m, n; tile = tm, tn } = t in
  let k = trips * unroll in
  let c = Shape.param ~shape:[ Int (m * n) ] 0 dt
  and a = Shape.param ~shape:[ Int (m * k) ] 1 dt
  and b = Shape.param ~shape:[ Int (k * n) ] 2 dt in
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and r = Ops.range ~axis_type:Weak (Int k) [ 2 ] in
  let upcast axis size amount =
    if amount = 1 then []
    else
      let pad =
        if size mod amount = 0 then [] else [ Opt.Padto { axis; amount } ]
      in
      pad @ [ Opt.Split { axis; amount; target = Upcast; top = false } ]
  in
  let opts_to_apply = upcast 2 k unroll @ upcast 1 n tn @ upcast 0 m tm in
  let open Ops.O in
  let a, b =
    factors ~computed
      (Ops.index a [ (i * int k) + r ])
      (Ops.index b [ (r * int n) + j ])
  in
  let held size at =
    let flag =
      Ops.index (Shape.param ~shape:[ Int size ] 3 Dtype.Bool) [ at ]
    in
    Ops.where flag (a * b) (Ops.const ~dtype:dt (`Float 0.))
  in
  let term =
    match flags with
    | None -> a * b
    | Some `Rows -> held Stdlib.(m * k) ((i * int k) + r)
    | Some `Columns -> held Stdlib.(k * n) ((r * int n) + j)
  in
  let sum = Ops.reduce term Add [ r ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply ())
    [ Ops.end_ (Ops.store (Ops.index c [ (i * int n) + j ]) sum) [ i; j ] ]

(* A product of 4 rows by 8 columns at a time, each row two vectors or one, 4
   terms a trip, and the flags that leave its terms on vectors. *)
let masked_tile =
  {
    dt = Float64;
    computed = 0;
    trips = 10;
    unroll = 4;
    shape = (8, 32);
    tile = (4, 8);
  }

let masks_in_vectors = [ ("a flag that a row's columns share", `Rows) ]

let pp_tiled ppf { dt; computed; trips; unroll; shape = m, n; tile = tm, tn } =
  Format.fprintf ppf
    "%a, %d factors computed, %d trips of %d, %dx%d in tiles of %dx%d" Dtype.pp
    dt computed trips unroll m n tm tn

let tiled_gen =
  Gen.with_pp pp_tiled
    Gen.(
      let* unroll = of_list [ 1; 2; 4; 8 ] in
      let* tm = int_range 1 4 in
      let* tn = of_list [ 1; 4; 8; 16 ] in
      let+ dt = of_list [ Dtype.Float32; Dtype.Float64 ]
      and+ computed = int_range 0 2
      and+ trips = int_range 2 (1200 / unroll)
      and+ m = int_range (tm + 1) ((3 * tm) + 1)
      and+ n = int_range (tn + 1) ((3 * tn) + 1) in
      { dt; computed; trips; unroll; shape = (m, n); tile = (tm, tn) })

(* Sums of 300 and 892 terms in steps of 4, whose last blocks take 11 trips and
   31, one of 301 in steps of 1, whose last takes 45, and one block. *)
let tiled_examples =
  let t =
    {
      dt = Float32;
      computed = 0;
      trips = 75;
      unroll = 4;
      shape = (8, 32);
      tile = (4, 16);
    }
  in
  [
    t;
    { t with dt = Float64; trips = 223; tile = (4, 8) };
    { t with trips = 301; unroll = 1; shape = (6, 19); tile = (3, 4) };
    { t with trips = 64 };
  ]

(* Whether a GPU's thread takes the sums of [t]'s tile in blocks: past 320 bytes
   of them it keeps one running sum an output. *)
let blocked_on_gpus { dt; tile = tm, tn; _ } =
  tm * tn * Dtype.itemsize dt <= 320

(* The lanes of [t]'s tile that a register of [ren] holds, where [t]'s outputs
   fill one: fewer give each unrolled lane a running sum of its own on a
   host. *)
let filled (ren : Renderer.t) { dt; tile = tm, tn; _ } =
  let file = Option.get ren.registers and size = Dtype.itemsize dt in
  if tm * tn * size < file.bytes then None else Some (file.bytes / size)

(* Each output has the bits it has in a kernel that takes its outputs by
   [alone], whose launch hands them to the host's cores in other blocks. *)
let same_in_any_tile ~alone ren compiled run t =
  let k = tiled_product t in
  let prg = compiled k in
  let blocks = blocks_of (Codegen.full_rewrite_to_sink k ren) in
  let m, n = t.shape and tm, tn = t.tile in
  cover "a short last block"
    (List.exists
       (fun (o, b) -> Thread_runs.(extent o * extent b) > t.trips)
       blocks);
  cover "one block" (List.is_empty blocks);
  cover "a padded tile" (m mod tm <> 0 || n mod tn <> 0);
  let st = Random.State.make [| m; n; t.trips |] in
  let operand size =
    float_values (nonzero_fractions ~dt:t.dt st (size * t.trips * t.unroll))
  in
  let inputs = [ (1, operand m); (2, operand n) ] in
  let outputs prg = List.assoc 0 (run prg inputs) in
  let alone = compiled (tiled_product { t with tile = alone }) in
  equal (array Dtypes.value) (outputs alone) (outputs prg)

(* Whether each of the [lanes] that a loop's trip adds into each of [outputs]
   float sums has a running sum of its own on [ren]: the outputs leave part of a
   host's register empty, and the lanes' running sums fit those that keep a core
   busy. A type narrower than a float32 is computed in one. *)
let own_sums (ren : Renderer.t) dt ~outputs ~lanes =
  match ren.registers with
  | Some { bytes = held; chains = Some chains; _ } ->
      let bytes = outputs * Int.max 4 (Dtype.itemsize dt) in
      bytes < held && bytes * lanes <= chains * held
  | _ -> false

(* [l] combined by [f]: the first half with the second while at least 4 are left
   and their number is even, then the rest in turn. *)
let rec by_halves f l =
  let n = List.length l in
  if n < 4 || n mod 2 <> 0 then List.fold_left f (List.hd l) (List.tl l)
  else by_halves f (List.map2 f (List.take (n / 2) l) (List.drop (n / 2) l))

(* The outputs of the product [t] of [a] and [b] by the order {!Codegen} states
   on [ren]: the trips in blocks, whose sums are added in order, and in a block
   each product added rounded once. Where a tile's outputs leave part of a
   host's register empty, each unrolled lane adds its products into a running
   sum of its own, and those are added by halves; elsewhere, and where the
   renderer does not state how many a core keeps in flight, a trip's products
   are added to each other, then to the running sum. *)
let summed_in_order (ren : Renderer.t) t a b =
  let { computed; trips; unroll; shape = m, n; tile = tm, tn; _ } = t in
  let apart = own_sums ren t.dt ~outputs:(tm * tn) ~lanes:unroll in
  let block = Chains.block ~lanes:unroll trips in
  let factor at x = if computed > at then 1. /. x else x in
  let output i j =
    let at trip lane =
      let k = (trip * unroll) + lane in
      (factor 0 a.((i * trips * unroll) + k), factor 1 b.((k * n) + j))
    in
    let add sum (x, y) = Float.fma x y sum in
    let own trips lane =
      List.fold_left (fun sum trip -> add sum (at trip lane)) 0. trips
    in
    let partial trip =
      let x, y = at trip 0 in
      let others = List.init (unroll - 1) (fun l -> at trip (l + 1)) in
      List.fold_left add (x *. y) others
    in
    let sum_of o =
      let first = o * block in
      let trips = List.init (Int.min block (trips - first)) (( + ) first) in
      if apart || unroll = 1 then
        by_halves ( +. ) (List.init unroll (own trips))
      else List.fold_left (fun sum t -> sum +. partial t) 0. trips
    in
    let blocks = (trips + block - 1) / block in
    List.fold_left ( +. ) 0. (List.init blocks sum_of)
  in
  Array.init (m * n) (fun o -> output (o / n) (o mod n))

let in_order_gen =
  let in_doubles t = { t with dt = Dtype.Float64 } in
  Gen.with_pp pp_tiled (Gen.map in_doubles tiled_gen)

let in_order_examples =
  let t =
    {
      dt = Float64;
      computed = 0;
      trips = 31;
      unroll = 4;
      shape = (3, 4);
      tile = (1, 1);
    }
  in
  [
    t;
    { t with tile = (1, 2) };
    { t with tile = (2, 1) };
    { t with tile = (3, 1); shape = (6, 5) };
    { t with tile = (1, 4); shape = (3, 8) };
    { t with unroll = 8; tile = (2, 1) };
    { t with trips = 301; unroll = 1; computed = 1 };
    { t with trips = 75; computed = 2 };
    { t with trips = 75; tile = (2, 2) };
    { t with trips = 757; unroll = 1; tile = (2, 1); computed = 2 };
    { t with trips = 754; unroll = 1; shape = (3, 2); tile = (2, 1) };
  ]

let adds_in_order ren run t =
  let { trips; unroll; shape = m, n; _ } = t in
  cover "a short last block" (trips mod Chains.block ~lanes:unroll trips > 0);
  cover "one block" (trips * unroll <= Chains.chain);
  cover "both factors computed" (t.computed = 2);
  let st = Random.State.make [| m; n; trips |] in
  let operand size = nonzero_fractions ~dt:t.dt st (size * trips * unroll) in
  let a = operand m in
  let b = operand n in
  let prg = Codegen.to_program (tiled_product t) ren in
  equal (array Dtypes.value)
    (float_values (summed_in_order ren t a b))
    (List.assoc 0 (run prg [ (1, float_values a); (2, float_values b) ]))

(* A reduction of lanes

   [y] of [outputs] elements, all of them upcast, each the reduction by [op] of
   [trips] trips of [lanes] unrolled lanes. A lane is an element, or the
   reduction by [inner] of [summed] of them, unrolled too. Where [twice], the
   innermost reduction is read twice, added to itself. *)
type laned = {
  dt : Dtype.t;
  op : Op.t;
  outputs : int;
  trips : int;
  lanes : int;
  inner : Op.t;
  summed : int;
  twice : bool;
}

let laned_reduction { dt; op; outputs; trips; lanes; inner; summed; twice } =
  let terms = trips * lanes in
  let axis n i = Ops.range ~axis_type:Weak (Int n) [ i ] in
  let o = axis outputs 0 and r = axis terms 1 and j = axis summed 2 in
  let x = Shape.param ~shape:[ Int (outputs * terms * summed) ] 1 dt
  and y = Shape.param ~shape:[ Int outputs ] 0 dt in
  let first = Ops.O.(((o * int terms) + r) * int summed) in
  let read r = if twice then Ops.O.(r + r) else r in
  let term =
    if summed = 1 then Ops.index x [ first ]
    else read (Ops.reduce (Ops.index x [ Ops.O.(first + j) ]) inner [ j ])
  in
  let value = Ops.reduce term op [ r ] in
  let value = if summed = 1 then read value else value in
  (* An axis of one element is none of the kernel's, and one taken whole is one
     no more: the last is taken first. *)
  let take before amount =
    let axis = List.length (List.filter (fun n -> n > 1) before) in
    if amount = 1 then []
    else [ Opt.Split { axis; amount; target = Upcast; top = false } ]
  in
  let opts_to_apply =
    take [ outputs; terms ] summed @ take [ outputs ] lanes @ take [] outputs
  in
  let stored = Ops.store (Ops.index y [ o ]) value in
  Ops.sink ~kernel:(Ops.kernel_info ~opts_to_apply ()) [ Ops.end_ stored [ o ] ]

(* Whether the terms of [k] are products that its sum adds as multiply-adds. *)
let adds_products k =
  Op.equal k.op Op.Add && Op.equal k.inner Op.Mul && k.summed > 1
  && (not k.twice)
  && List.exists (Dtype.equal k.dt) Dtype.[ Float32; Float64 ]

let has_own_sums ren k =
  k.trips > 1 && Dtype.is_float k.dt && Op.equal k.op Op.Add
  && own_sums ren k.dt ~outputs:k.outputs ~lanes:k.lanes

(* What [k] stores of the elements [x], by the order {!Codegen} states on [ren]:
   a trip's lanes in turn, then the trips, or each lane over the trips, then the
   lanes by halves, where a float sum's have running sums of their own. A float
   sum's trips are in blocks, whose sums are added in order. A product is added
   rounded once, the first of a trip's lanes alone. No order changes an
   integer's bits. *)
let laned_in_order ren k x =
  let { dt; op; outputs; trips; lanes; inner; summed; twice } = k in
  let combine op a b = Ops.exec_alu op dt [ a; b ] in
  let in_turn op l = List.fold_left (combine op) (List.hd l) (List.tl l) in
  let read v = if twice then combine Op.Add v v else v in
  let elements (o, r) =
    let at j = x.((((o * trips * lanes) + r) * summed) + j) in
    List.init summed (fun j -> (at j :> Dtype.const))
  in
  let term at =
    let v = in_turn inner (elements at) in
    if summed = 1 then v else read v
  in
  let onto acc at =
    if not (adds_products k) then combine op acc (term at)
    else
      let l = elements at in
      let a = in_turn inner (List.take (summed - 1) l) in
      Ops.exec_alu Op.Mulacc dt [ a; List.nth l (summed - 1); acc ]
  in
  let start = Ops.identity_element op dt in
  let block =
    if Dtype.is_float dt && Op.equal op Op.Add then Chains.block ~lanes trips
    else trips
  in
  let output o =
    let at t l = (o, (t * lanes) + l) in
    let trip t =
      let others = List.init (lanes - 1) (fun l -> at t (l + 1)) in
      List.fold_left onto (term (at t 0)) others
    in
    let sum_of b =
      let first = b * block in
      let ts = List.init (Int.min block (trips - first)) (( + ) first) in
      let own l = List.fold_left (fun acc t -> onto acc (at t l)) start ts in
      if has_own_sums ren k || lanes = 1 then
        by_halves (combine op) (List.init lanes own)
      else List.fold_left (fun acc t -> combine op acc (trip t)) start ts
    in
    let v =
      if trips = 1 then trip 0
      else in_turn op (List.init ((trips + block - 1) / block) sum_of)
    in
    if summed = 1 then read v else v
  in
  Array.init outputs output

let laned_gen =
  let pp ppf { dt; op; outputs; trips; lanes; inner; summed; twice } =
    Format.fprintf ppf "%d %a by %s of %d trips of %d lanes of %d by %s%s"
      outputs Dtype.pp dt (Op.name op) trips lanes summed (Op.name inner)
      (if twice then ", read twice" else "")
  in
  Gen.with_pp pp
    Gen.(
      let+ dt =
        of_list
          Dtype.
            [ Float16; Bfloat16; Float32; Float64; Int8; Uint16; Int32; Uint64 ]
      and+ op = of_list Op.[ Add; Add; Max; Mul ]
      and+ outputs = of_list [ 1; 2; 3; 4; 8 ]
      and+ trips = of_list [ 1; 2; 3; 15; 75 ]
      and+ lanes = int_range 1 17
      and+ inner = of_list Op.[ Add; Mul; Max ]
      and+ summed = of_list [ 1; 1; 2; 3; 4; 6 ]
      and+ twice = of_list [ false; false; true ] in
      { dt; op; outputs; trips; lanes; inner; summed; twice })

let laned_examples =
  let t =
    {
      dt = Dtype.Float32;
      op = Op.Add;
      outputs = 1;
      trips = 3;
      lanes = 4;
      inner = Op.Add;
      summed = 1;
      twice = false;
    }
  in
  List.concat_map
    (fun lanes ->
      [
        { t with lanes };
        { t with lanes; dt = Float64; outputs = 3 };
        { t with lanes; dt = Int32; op = Max; trips = 1 };
        { t with lanes; dt = Uint64; op = Max; outputs = 2 };
        { t with lanes; op = Max; summed = 4 };
        { t with lanes; inner = Mul; summed = 2 };
        { t with lanes; inner = Mul; summed = 3; trips = 1; outputs = 2 };
        { t with lanes; summed = 4; trips = 1; twice = true };
        { t with lanes; trips = 257 };
      ])
    [ 2; 3; 4; 6; 7; 8; 12; 16; 17 ]

(* The elements, which reach every bound of an integer. A float's have 4 orders
   of magnitude, so that no two orders of a sum of several are likely to round
   alike, and an extremum's are among them zeros of both signs and NaN, of which
   it takes the one its order gives. *)
let laned_elements { dt; op; outputs; trips; lanes; summed; _ } =
  let n = outputs * trips * lanes * summed in
  let st = Random.State.make [| n; lanes |] in
  if Dtype.is_float dt then
    let special v =
      if Op.equal op Op.Max && Random.State.int st 4 = 0 then
        [| 0.; -0.; Float.nan |].(Random.State.int st 3)
      else v
    in
    nonzero_fractions ~dt:Float64 st n
    |> Array.map (fun v -> Dtype.truncate dt (`Float (special v)))
  else
    Array.init n (fun _ ->
        Dtype.truncate dt (`Int (Bigint.of_int (Random.State.bits st * 5))))

let reduces_lanes_in_order ren run k =
  cover "no loop" (k.trips = 1);
  cover "a loop" (k.trips > 1);
  cover "a reduction of reductions" (k.summed > 1);
  cover "products added in no loop" (adds_products k && k.trips = 1);
  cover "a reduction read twice" k.twice;
  cover "lanes no power of two" (k.lanes land (k.lanes - 1) <> 0);
  let chains = Option.bind ren.Renderer.registers (fun file -> file.chains) in
  if Option.is_some chains then (
    let own = has_own_sums ren k && k.lanes > 3 in
    cover "running sums a lane" own;
    cover "running sums a lane, in blocks"
      (own && k.trips * k.lanes > Chains.chain));
  let x = laned_elements k in
  let prg = Codegen.to_program (laned_reduction k) ren in
  let stored = Array.map (fun v -> (v :> Dtype.const)) in
  equal (array Dtypes.const) (laned_in_order ren k x)
    (stored (List.assoc 0 (run prg [ (1, x) ])))

(* The product [t] where a flag holds, one for each element of [a] or of [b],
   has the bits of the product of factors that are 0 where it doesn't. There the
   factor the flags are of is infinite, which no output may show. The lanes of a
   vector run along the tile's longer side, and so do the flags or not: they are
   side by side in memory, apart, or one for the run. *)
let masked_as_zeroed ren run (t, flags) =
  let { dt; computed; trips; unroll; shape = m, n; tile = tm, tn } = t in
  let k = trips * unroll and along_columns = tn >= tm in
  let bytes = Int.max tm tn * Dtype.itemsize dt in
  cover "flags side by side" (flags = `Columns && along_columns && tn > 1);
  cover "flags apart" (flags = `Rows && not along_columns);
  cover "one flag a run" (flags = `Rows && along_columns && tn > 1);
  cover "4 lanes, less than a register"
    (Int.max tm tn = 4 && Dtype.equal dt Float32);
  cover "a register or more" (bytes >= 32);
  let st = Random.State.make [| m; n; trips |] in
  let a = nonzero_fractions ~dt st (m * k)
  and b = nonzero_fractions ~dt st (k * n) in
  let of_a = flags = `Rows in
  let held =
    Array.init
      (if of_a then m * k else k * n)
      (fun _ -> Random.State.int st 3 > 0)
  in
  (* [x], [zero] where its flag fails; a computed factor is the reciprocal. *)
  let where_held ~computed ~zero x =
    let failed = if computed then 1. /. zero else zero in
    Array.mapi (fun i x -> if held.(i) then x else failed) x
  in
  let inputs zero =
    let zeroed ~computed = where_held ~computed ~zero in
    if of_a then (zeroed ~computed:(computed > 0) a, b)
    else (a, zeroed ~computed:(computed > 1) b)
  in
  let outputs ?flags zero =
    let a, b = inputs zero in
    let masks = Array.map (fun h -> `Bool h) held in
    let prg = Codegen.to_program (tiled_product ?flags t) ren in
    run prg
      ([ (1, float_values a); (2, float_values b) ]
      @ if flags = None then [] else [ (3, masks) ])
    |> List.assoc 0
  in
  equal (array Dtypes.value) (outputs 0.) (outputs ~flags Float.infinity)

let flagged_gen =
  let pp ppf (t, flags) =
    Format.fprintf ppf "%a, a flag for each element of %s" pp_tiled t
      (match flags with `Rows -> "a" | `Columns -> "b")
  in
  Gen.with_pp pp (Gen.pair tiled_gen (Gen.of_list [ `Rows; `Columns ]))

let flagged_examples =
  let t =
    {
      dt = Float32;
      computed = 0;
      trips = 10;
      unroll = 4;
      shape = (8, 16);
      tile = (4, 1);
    }
  in
  let both t = [ (t, `Rows); (t, `Columns) ] in
  List.concat_map both
    [
      t;
      { t with dt = Float64 };
      { t with tile = (1, 4) };
      { t with tile = (2, 4); dt = Float64; computed = 2 };
      { t with tile = (4, 8); computed = 1 };
      { t with trips = 40; unroll = 1; tile = (1, 8) };
    ]

(* The kernel contract's [β(n)]: the most roundings a term of a float sum of [n]
   terms passes. *)
let most_roundings n = (((5 * min n 256) + 3) / 4) + ((n + 127) / 128)

(* A sum of [1] and [n - 1] terms of half a unit in its last place, each of
   which an addition to [1] loses: one running sum of a quarter of them, the
   most a lane of 4 takes, errs by more than the bound from 1300 terms on. *)
let within_bound ren (outputs, trips, unroll) =
  let n = trips * unroll and m = outputs + 1 in
  let t =
    {
      dt = Float32;
      computed = 0;
      trips;
      unroll;
      shape = (m, 2);
      tile = (outputs, 1);
    }
  in
  let half = 0x1p-24 in
  let a = Array.init (m * n) (fun i -> if i mod n = 0 then 1. else half) in
  let b = Array.make (n * 2) 1. in
  let prg = Codegen.to_program (tiled_product t) (Lazy.force ren) in
  let exact = 1. +. (float_of_int (n - 1) *. half) in
  let gamma k = float_of_int k *. half /. (1. -. (float_of_int k *. half)) in
  let bound = (half +. gamma (most_roundings n)) *. exact in
  let run = Run.on_host prg [ (1, float_values a); (2, float_values b) ] in
  Array.iter
    (function
      | `Float x ->
          Windtrap.at_most float_exact ~than:bound (Float.abs (x -. exact))
      | _ -> fail "an output is no float")
    (List.assoc 0 run)

let muladd n =
  let out = Shape.param ~shape:[ Int n ] 0 Float32 in
  let x k = Ops.index (Shape.param ~shape:[ Int n ] k Float32) in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let value = Ops.add (Ops.mul (x 1 [ i ]) (x 2 [ i ])) (x 3 [ i ]) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) value) [ i ] ]

let occurrences sub s =
  let n = String.length sub in
  let rec go i count =
    if i + n > String.length s then count
    else go (i + 1) (if String.sub s i n = sub then count + 1 else count)
  in
  go 0 0

(* A host program's source without the overloads that compute a vector builtin
   lane by lane under a Clang without it. *)
let kernel_source prg =
  let overload = String.starts_with ~prefix:"static inline __attribute__" in
  String.split_on_char '\n' (source prg)
  |> List.filter (fun line -> not (overload line))
  |> String.concat "\n"

(* Whether each unrolled lane of a float sum has a running sum of its own on the
   host, as its register file decides. Elsewhere a trip's 4 products are added
   to each other first, by a product and 3 multiply-adds. *)
let lanes_apart () =
  let file = (Lazy.force host).registers in
  Option.is_some (Option.bind file (fun f -> f.Renderer.chains))

let multiply_adds =
  group "multiply-adds"
    [
      cases "a sum of products adds each into its running sum rounded once, of"
        ~id:string_of_int [ 2; 64 ] (fun n ->
          (* The first term's sum adds [next] after it: the term 32 where each
             of 64 terms' lanes, 16 at most, has a sum of its own. *)
          let next = if n = 64 && lanes_apart () then 32 else 1 in
          let k = dot n in
          let c = in_c k and prg = for_host k in
          contains ~sub:"__builtin_fmaf(" (source c);
          let x = 1. +. 0x1p-12 in
          let terms first second =
            Array.init n (fun i ->
                `Float
                  (if i = 0 then first else if i = next then second else 0.))
          in
          let out =
            Run.on_host prg
              [ (1, terms (-.(1. +. 0x1p-11)) x); (2, terms 1. x) ]
          in
          equal (array Dtypes.value) [| `Float 0x1p-24 |] (List.assoc 0 out));
      test
        "a sum of products unrolled beside upcast lanes adds each into its \
         running sum rounded once" (fun () ->
          let rows = 8 and n = 16 in
          let k = matvec ~rows n in
          let c = in_c k and prg = for_host k in
          (* The running sums of a trip's lanes are one vector where they are
             apart. The first term's sum adds [next] after it. *)
          let count, next = if lanes_apart () then (1, 4) else (3, 1) in
          equal int ~msg:"multiply-adds in the source" count
            (occurrences "__builtin_elementwise_fma(" (source c));
          let x = 1. +. 0x1p-12 in
          let row first second =
            List.init n (fun k ->
                `Float
                  (if k = 0 then first else if k = next then second else 0.))
          in
          let a =
            List.init rows (fun _ -> row (-.(1. +. 0x1p-11)) x)
            |> List.concat |> Array.of_list
          in
          let out = Run.on_host prg [ (1, a); (2, Array.of_list (row 1. x)) ] in
          equal (array Dtypes.value)
            (Array.make rows (`Float 0x1p-24))
            (List.assoc 0 out));
      test
        "a sum of products over a loop beside two upcast axes adds each into \
         its running sum rounded once" (fun () ->
          let n = 2 in
          let k = tile n in
          let c = in_c k and prg = for_host k in
          (* each run of 4 lanes adds its product as one multiply-add *)
          equal int ~msg:"multiply-adds in the source" 2
            (occurrences "__builtin_elementwise_fma(" (source c));
          let x = 1. +. 0x1p-12 in
          let a = [| -.(1. +. 0x1p-11); x; -.(1. +. 0x1p-11); x |] in
          let b = Array.concat [ Array.make 4 1.; Array.make 4 x ] in
          let out =
            Run.on_host prg [ (1, float_values a); (2, float_values b) ]
          in
          equal (array Dtypes.value)
            (Array.make 8 (`Float 0x1p-24))
            (List.assoc 0 out));
      test
        "a sum of products whose operand decodes through a bitcast \
         multiply-adds vectors" (fun () ->
          let rows = 8 and n = 16 in
          let k = decoded_matvec ~rows n in
          let c = in_c k and prg = for_host k in
          (* each adds a vector of the decoded powers *)
          equal int ~msg:"multiply-adds of vectors"
            (if lanes_apart () then 1 else 3)
            (occurrences "__builtin_elementwise_fma(" (source c));
          equal int ~msg:"multiply-adds of one lane" 0
            (occurrences "__builtin_fmaf(" (kernel_source c));
          (* row [i] holds the powers [2^(i mod 3)], [b] the integers [k]: every
             sum is exact, [2^(i mod 3)] times 120 *)
          let e =
            Array.init (rows * n) (fun j ->
                `Int (Bigint.of_int (127 + (j / n mod 3))))
          and b = Array.init n (fun k -> `Float (Float.of_int k)) in
          let out = Run.on_host prg [ (1, e); (2, b) ] in
          equal (array Dtypes.value)
            (Array.init rows (fun i -> `Float (Float.ldexp 120. (i mod 3))))
            (List.assoc 0 out));
      cases "a sum fuses"
        ~id:(fun (name, _, _) -> name)
        sources_of_products
        (fun (_, sum, fuses) ->
          equal bool fuses (Option.is_some (Mulacc.factors sm_89 sum)));
      group
        "a product under a mask, in any tile, has the bits of its factors with \
         zeros where the mask fails"
        (List.map
           (fun (name, on) ->
             prop ~count:24 ~examples:flagged_examples name
               (Gen.such_that (fun (t, _) -> blocked_on_gpus t) flagged_gen)
               (fun x ->
                 let ren, run = on () in
                 masked_as_zeroed ren run x))
           fused_on);
      test
        "a sum with rows that repeat, each entry computed apart, is no vector"
        (fun () ->
          let p slot = Shape.param ~shape:[ Int 4 ] slot Dtype.Float32 in
          let load slot i = Ops.load (Ops.index (p slot) [ Ops.int i ]) [] in
          let row =
            Shape.stack Ops.O.[ load 1 0 * load 1 1; load 1 2 * load 1 3 ]
          in
          let rows = Shape.stack [ row; row ] in
          let loaded =
            Shape.reshape (Shape.stack (List.init 4 (load 2))) [ Int 2; Int 2 ]
          in
          let vectors = Vectors.v (Lazy.force host) in
          is_none (Vectors.operation vectors Ops.O.(rows + loaded)));
      test "an operation on the rows of a value is one on their lanes in order"
        (fun () ->
          let x = Shape.param ~shape:[ Int 6 ] 1 Dtype.Float32 in
          let load i = Ops.load (Ops.index x [ Ops.int i ]) [] in
          let columns =
            Shape.reshape (Shape.stack (List.init 6 load)) [ Int 3; Int 2 ]
          in
          let rows = Shape.permute columns [ 1; 0 ] in
          let row i = Ops.index rows [ Ops.int i ] in
          let of_loads l = Shape.stack (List.map load l) in
          let vectors = Vectors.v (Lazy.force host) in
          equal (option Uops.uop)
            (Some Ops.O.(of_loads [ 0; 2; 4 ] + of_loads [ 1; 3; 5 ]))
            (Vectors.operation vectors Ops.O.(row 0 + row 1)));
      cases "a host product under a mask adds no term in one lane"
        ~id:(fun ((name, _), (flags, _)) -> name ^ ", " ^ flags)
        (List.concat_map
           (fun ren -> List.map (fun flags -> (ren, flags)) masks_in_vectors)
           [ ("the host's renderer", host); ("Clang", host_clang) ])
        (fun ((_, ren), (_, flags)) ->
          let k = tiled_product ~flags masked_tile in
          let in_one_lane u = Ops.is Op.Mulacc u && Shape.shape u = [] in
          equal int 0
            (List.length
               (List.filter in_one_lane
                  (Ops.toposort ~calls:Skip
                     (Codegen.full_rewrite_to_sink k (Lazy.force ren))))));
      group
        "a sum of products padded computes the bits of its factors with zeros \
         appended"
        (List.map
           (fun (name, on) ->
             prop ~count:20 ~examples:padded_examples name padded_gen (fun x ->
                 let ren, run = on () in
                 padded_appended ren run x))
           fused_on);
      prop ~count:24 ~examples:tiled_examples
        "an output of a product has the same bits in any tile of outputs that \
         fills a register"
        (Gen.such_that
           (fun t -> Option.is_some (filled (Lazy.force host) t))
           tiled_gen)
        (fun t ->
          let r = Lazy.force host in
          let compiled k = Codegen.to_program k r in
          let alone = (1, Option.get (filled r t)) in
          same_in_any_tile ~alone r compiled (fun prg -> Run.on_host prg) t);
      group "a sum of products adds its terms in the order stated"
        (List.map
           (fun (name, ren) ->
             prop ~count:40 ~examples:in_order_examples name in_order_gen
               (fun t ->
                 let ren = Lazy.force ren in
                 cover "outputs that leave a register part empty"
                   (t.unroll > 1 && Option.is_none (filled ren t));
                 cover "outputs that fill one"
                   (t.unroll > 1 && Option.is_some (filled ren t));
                 adds_in_order ren (fun prg -> Run.on_host prg) t))
           [ ("by the host's renderer", host); ("by Clang", host_clang) ]
        @ List.map
            (fun renderer ->
              prop ~count:24 ~examples:in_order_examples
                (Printf.sprintf "on CUDA, by the renderer %s" renderer)
                (Gen.such_that blocked_on_gpus in_order_gen) (fun t ->
                  let d, r = on_cuda_by renderer in
                  adds_in_order r (fun prg -> Run.on d prg) t))
            cuda_renderers);
      cases "a sum of products of lanes adds each product rounded once" ~id:fst
        [ ("by the host's renderer", host); ("by Clang", host_clang) ]
        (fun (_, ren) ->
          let k =
            {
              dt = Float32;
              op = Add;
              outputs = 1;
              trips = 1;
              lanes = 2;
              inner = Mul;
              summed = 2;
              twice = false;
            }
          in
          (* The second product is [1 + 2^-11 + 2^-24], a float32's tie. *)
          let y = 1. +. 0x1p-12 in
          let x = float_values [| -.(1. +. 0x1p-11); 1.; y; y |] in
          let prg = Codegen.to_program (laned_reduction k) (Lazy.force ren) in
          equal (array Dtypes.value)
            [| `Float 0x1p-24 |]
            (List.assoc 0 (Run.on_host prg [ (1, x) ])));
      group "a reduction combines its lanes in the order stated"
        (List.map
           (fun (name, ren) ->
             prop ~count:60 ~examples:laned_examples name laned_gen (fun k ->
                 let ren = Lazy.force ren in
                 reduces_lanes_in_order ren (fun prg -> Run.on_host prg) k))
           [ ("by the host's renderer", host); ("by Clang", host_clang) ]);
      cases
        "a sum of products of few outputs errs within the kernel contract's \
         bound"
        ~id:(fun ((name, _), (outputs, trips, unroll)) ->
          Printf.sprintf "%s, %d outputs, %d trips of %d" name outputs trips
            unroll)
        (List.concat_map
           (fun ren ->
             List.map
               (fun t -> (ren, t))
               [ (1, 4096, 4); (2, 4096, 4); (1, 1023, 8); (3, 2000, 2) ])
           [ ("the host's renderer", host); ("Clang", host_clang) ])
        (fun ((_, ren), t) -> within_bound ren t);
      group "an output of a product has the same bits in any tile of outputs"
        (List.map
           (fun renderer ->
             prop ~count:24 ~examples:tiled_examples
               (Printf.sprintf "on CUDA, by the renderer %s" renderer)
               (Gen.such_that blocked_on_gpus tiled_gen) (fun t ->
                 let d, r = on_cuda_by renderer in
                 same_in_any_tile ~alone:(1, 1) r (compiled_for r)
                   (fun prg -> Run.on d prg)
                   t))
           cuda_renderers);
      test "a product and a sum outside a reduction are not fused" (fun () ->
          not_contains ~sub:"fma" (source (in_c (muladd 4))));
    ]

(* Multiply-adds of narrow floats

   A float multiply-add is [x * y + z] rounded once to its type. The lanes that
   tell one rounding from two lie off a midpoint of the type by less than a
   float32 resolves: rounded to a float32 first, such a sum lands on the
   midpoint, which then ties to even. For halves, [1 + 2^-10] times [1 - 2^-11]
   plus [9 2^-24] is [1 + 2^-11 + 2^-24], whose half is [1 + 2^-10]; through a
   float32 it is [1]. *)

type narrow = {
  dt : Dtype.t;
  storage : Dtype.t;  (** the unsigned integer of its width *)
  precision : int;  (** bits of a significand, the leading one included *)
  emin : int;  (** the exponent of the least normal value *)
  greatest : int;  (** the bits of the greatest finite value *)
  below : int;  (** the bits of the greatest value below [2^(emin / 2)] *)
  specials : int list;
      (** the bits of its NaNs, infinities and negative zero, those it has *)
  midpoints : ((int * int) * (int * int)) option;
      (** the bounds of [q] in a product [o m 2^q] on a midpoint whose float32 a
          value of the type cannot move, and of [j] that keep [m 2^j] normal;
          [None] where no such product is finite *)
}

let float16s =
  {
    dt = Float16;
    storage = Uint16;
    precision = 11;
    emin = -14;
    greatest = 0x7bff;
    below = 0x2bff;
    specials = [ 0x7e00; 0xfe00; 0x7c00; 0xfc00; 0x8000 ];
    midpoints = Some ((-10, 2), (-15, 5));
  }

let bfloat16s =
  {
    dt = Bfloat16;
    storage = Uint16;
    precision = 8;
    emin = -126;
    greatest = 0x7f7f;
    below = 0x217f;
    specials = [ 0x7fc0; 0xffc0; 0x7f80; 0xff80; 0x8000 ];
    midpoints = Some ((-40, 40), (-100, 100));
  }

let e5m2s =
  {
    dt = Fp8e5m2;
    storage = Uint8;
    precision = 3;
    emin = -14;
    greatest = 0x7b;
    below = 0x1f;
    specials = [ 0x7e; 0xfe; 0x7c; 0xfc; 0x80 ];
    midpoints = Some ((6, 11), (-13, 13));
  }

let e5m2fnuzs =
  {
    dt = Fp8e5m2fnuz;
    storage = Uint8;
    precision = 3;
    emin = -15;
    greatest = 0x7f;
    below = 0x1f;
    specials = [ 0x80 ];
    midpoints = Some ((6, 11), (-13, 13));
  }

(* A float32 resolves every sum of these near a midpoint: a value that leaves a
   product's float32 on a midpoint has too few bits to land that far below
   it. *)
let e4m3s =
  {
    dt = Fp8e4m3;
    storage = Uint8;
    precision = 4;
    emin = -6;
    greatest = 0x7e;
    below = 0x17;
    specials = [ 0x7f; 0xff; 0x80 ];
    midpoints = None;
  }

let e4m3fnuzs =
  {
    dt = Fp8e4m3fnuz;
    storage = Uint8;
    precision = 4;
    emin = -7;
    greatest = 0x7f;
    below = 0x1f;
    specials = [ 0x80 ];
    midpoints = None;
  }

let float_of (v : Dtype.value) =
  match v with `Float f -> f | _ -> invalid_arg "a narrow float is a float"

let rounded f x = float_of (Dtype.truncate f.dt (`Float x))

let of_bits f b =
  float_of (Dtype.bitcast f.storage f.dt (`Int (Bigint.of_int b)))

(* The distance between the values of [f] around [x], a finite value. *)
let spacing f x =
  let _, e = Float.frexp x in
  Float.ldexp 1. (max (e - 1) f.emin - (f.precision - 1))

let is_midpoint f x =
  let w = spacing f x in
  Float.rem (Float.abs x) w = w /. 2.

let sum (x, y, z) = Sys.opaque_identity (x *. y) +. z

(* [x * y + z] rounded once to [f], for [x], [y] and [z] of [f], whose product
   is exact in a double. The sum is [s + e] exactly, [s] the double nearest it.
   No midpoint of [f] lies strictly between [s] and the sum, so the sum rounds
   as [s] does, but where [s] is a midpoint: then [e] says on which side of it
   the sum lies, and it ties only where [e] is zero. A NaN or an infinity makes
   [s] and [e] NaN or infinite, and [s] is then the value. *)
let fma f x y z =
  let p = Sys.opaque_identity (x *. y) in
  let s = p +. z in
  let d = s -. p in
  let e = p -. (s -. d) +. (z -. d) in
  if Float.is_nan e || e = 0. || not (is_midpoint f s) then rounded f s
  else
    let w = spacing f s in
    rounded f (if e > 0. then s +. (w /. 2.) else s -. (w /. 2.))

(* A value of [f] of at most the bits [greatest], of either sign, but for a
   negative zero where [f] has none. *)
let narrow_value f greatest =
  let open Gen in
  let sign = 1 lsl ((8 * Dtype.itemsize f.storage) - 1) in
  let+ magnitude = int_range 0 greatest and+ negative = bool in
  let signed = magnitude <> 0 || List.mem sign f.specials in
  of_bits f (if negative && signed then magnitude lor sign else magnitude)

(* Values whose product is a midpoint of [f], [o m 2^q], as [o 2^i] times [m
   2^(q - i)] with [o] and [m] odd and [o m] of one bit more than [f]'s
   significand, and [q]. *)
let on_midpoint f (products, scales) =
  let open Gen in
  let p = f.precision in
  (* the odd [m] of [p] bits whose product by [o] has [p + 1] bits are [2k + 1]
     for [k] in [ks o] *)
  let ks o =
    let lo = ((1 lsl p) + o - 1) / o and hi = ((1 lsl (p + 1)) - 1) / o in
    (lo / 2, (hi - 1) / 2)
  in
  let os =
    List.filter
      (fun o ->
        let lo, hi = ks o in
        o < 1 lsl p && lo <= hi)
      [ 3; 5; 7; 9; 11; 13; 15 ]
  in
  let* o = of_list os in
  let* k = int_range (fst (ks o)) (snd (ks o)) in
  let* q = int_range (fst products) (snd products) in
  let+ i = int_range (max (-4) (q - snd scales)) (min 4 (q - fst scales))
  and+ negative = bool in
  let x = Float.ldexp (Float.of_int o) i in
  ( (if negative then -.x else x),
    Float.ldexp (Float.of_int ((2 * k) + 1)) (q - i),
    q )

(* Values whose product is a midpoint of [f] ({!on_midpoint}), and a value too
   small to move a float32 off it, or a zero. *)
let off_midpoint f bounds =
  let open Gen in
  let* x, y, q = on_midpoint f bounds in
  let least = f.emin - (f.precision - 1) in
  let top = q + f.precision - 25 in
  let+ t = int_range (max (least - 1) (top - 30)) top and+ negative = bool in
  let z = if t < least then 0. else Float.ldexp 1. t in
  (x, y, if negative then -.z else z)

(* The greatest finite value of [f] times one, plus a value of up to about two
   spacings there: sums around the bound past which [f] overflows, half a
   spacing above that value. *)
let near_greatest f =
  let open Gen in
  let p = f.precision and g = of_bits f f.greatest in
  let _, e = Float.frexp (spacing f g) in
  let+ k = int_range 1 ((1 lsl p) - 1)
  and+ t = int_range (e - 1 - p) (e - p)
  and+ x_negative = bool
  and+ z_negative = bool in
  let sign negative v = if negative then -.v else v in
  (sign x_negative g, 1., sign z_negative (Float.ldexp (Float.of_int k) t))

(* A product on a midpoint of [f]'s top binade beside an addend of its least
   normal binade, whose half a flushing target may read as a zero. *)
let beside_least f =
  let open Gen in
  let _, e = Float.frexp (of_bits f f.greatest) in
  let q = e - 1 - f.precision in
  let+ x, y, _ = on_midpoint f ((q, q), (0, q))
  and+ j = int_range 0 ((1 lsl (f.precision - 1)) - 1)
  and+ negative = bool in
  let z =
    Float.ldexp (1. +. Float.ldexp (Float.of_int j) (1 - f.precision)) f.emin
  in
  (x, y, if negative then -.z else z)

(* The infinities of [f], those it has. *)
let infinities f =
  List.filter
    (fun v -> Float.abs v = Float.infinity)
    (List.map (of_bits f) f.specials)

(* A value of [f]'s least normal binade of either sign, whose half is subnormal,
   beside an infinity, in either order, and an addend. *)
let beside_infinity f =
  let open Gen in
  let p = f.precision in
  let+ j = int_range 0 ((1 lsl (p - 1)) - 1)
  and+ negative = bool
  and+ infinity = of_list (infinities f)
  and+ swapped = bool
  and+ z = narrow_value f f.greatest in
  let x = Float.ldexp (1. +. Float.ldexp (Float.of_int j) (1 - p)) f.emin in
  let x = if negative then -.x else x in
  if swapped then (infinity, x, z) else (x, infinity, z)

let narrow_triples f =
  let open Gen in
  let any = narrow_value f f.greatest in
  (* two values below [2^(emin / 2)] and a subnormal, whose sum is often
     subnormal *)
  let tiny =
    triple (narrow_value f f.below) (narrow_value f f.below)
      (narrow_value f ((1 lsl (f.precision - 1)) - 1))
  in
  let special = map (of_bits f) (of_list f.specials) in
  let any_or_special = frequency [ (1, special); (1, any) ] in
  let near =
    match f.midpoints with
    | None -> []
    | Some bounds -> [ (3, off_midpoint f bounds) ]
  in
  let infinite = if infinities f = [] then [] else [ (1, beside_infinity f) ] in
  let lane =
    frequency
      ([
         (2, triple any any any);
         (1, tiny);
         (1, triple any_or_special any_or_special any_or_special);
         (1, near_greatest f);
         (1, beside_least f);
       ]
      @ near @ infinite)
  in
  with_pp
    (fun ppf lanes ->
      Array.iter
        (fun (x, y, z) -> Format.fprintf ppf "(%h, %h, %h) " x y z)
        lanes)
    (array ~size:(constant 8) lane)

(* [out[i] = a[i] * b[i] + c[i]] over [n] values of [dt], a multiply-add the
   graph states, its lanes upcast by [lanes]. *)
let narrow_muladd dt ~lanes n =
  let x k = Ops.index (Shape.param ~shape:[ Int n ] k dt) in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let opts =
    if lanes = 1 then []
    else
      [ Opt.Split { axis = 0; amount = lanes; target = Upcast; top = false } ]
  in
  let value = Ops.alu (x 1 [ i ]) Op.Mulacc [ x 2 [ i ]; x 3 [ i ] ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ (Ops.store (x 0 [ i ]) value) [ i ] ]

(* A lane is exempt on a target that flushes subnormals where an operand, the
   product, the sum or the result is below [least], the least normal value of
   the narrow float (MSL 4.1 §8.1, §8.5). *)
let exempt least (x, y, z) h =
  let below v = v <> 0. && Float.abs v < least in
  List.exists below [ x; y; z; x *. y; sum (x, y, z); h ]

(* [run] compiles a kernel and returns the narrow float's least normal value if
   the target flushes subnormals, and how the kernel runs. *)
let muladd_rounds_once f run lanes =
  let n = 8 in
  let prg = lazy (run (narrow_muladd f.dt ~lanes n)) in
  prop ~count:200 (Printf.sprintf "in %d lanes" lanes) (narrow_triples f)
    (fun triples ->
      let flushes, run = Lazy.force prg in
      let column g = Array.map (fun t -> `Float (g t)) triples in
      let expected = Array.map (fun (x, y, z) -> fma f x y z) triples in
      let f32 x = Int32.float_of_bits (Int32.bits_of_float x) in
      let g = of_bits f f.greatest in
      let is_special v =
        Float.is_nan v || Float.abs v = Float.infinity || 1. /. v < 0.
      in
      if Option.is_some f.midpoints then
        cover "a lane off a midpoint, on it as a float32"
          (Array.exists
             (fun t ->
               let s = sum t in
               is_midpoint f (f32 s) && not (is_midpoint f s))
             triples);
      cover "a lane on a midpoint"
        (Array.exists (fun t -> is_midpoint f (sum t)) triples);
      cover "a lane within half a spacing past the greatest finite value"
        (Array.exists
           (fun t ->
             let s = Float.abs (sum t) in
             s > g && s <= g +. (spacing f g /. 2.))
           triples);
      cover "a lane further past it"
        (Array.exists
           (fun t ->
             let s = Float.abs (sum t) in
             s > g +. (spacing f g /. 2.) && s < Float.infinity)
           triples);
      cover "a subnormal lane"
        (Array.exists
           (fun h -> h <> 0. && Float.abs h < Float.ldexp 1. f.emin)
           expected);
      let top = Float.ldexp 1. (snd (Float.frexp g) - 1)
      and least = Float.ldexp 1. f.emin in
      cover
        "a product on a midpoint of the top binade beside an addend of the \
         least normal binade"
        (Array.exists
           (fun (x, y, z) ->
             let p = x *. y in
             Float.abs p >= top
             && is_midpoint f p && z <> 0.
             && Float.abs z < 2. *. least)
           triples);
      if infinities f <> [] then
        cover "a value of the least normal binade times an infinity"
          (Array.exists
             (fun (x, y, _) ->
               let least_binade v =
                 v <> 0. && Float.abs v < Float.ldexp 2. f.emin
               in
               (least_binade x && Float.abs y = Float.infinity)
               || (least_binade y && Float.abs x = Float.infinity))
             triples);
      cover "a lane of a NaN, an infinity or a negative zero"
        (Array.exists
           (fun (x, y, z) -> is_special x || is_special y || is_special z)
           triples);
      let out =
        run
          [
            (1, column (fun (x, _, _) -> x));
            (2, column (fun (_, y, _) -> y));
            (3, column (fun (_, _, z) -> z));
          ]
      in
      let kept =
        List.filter
          (fun i ->
            match flushes with
            | None -> true
            | Some least -> not (exempt least triples.(i) expected.(i)))
          (List.init n Fun.id)
      in
      let actual = List.assoc 0 out in
      equal (list Dtypes.value)
        (List.map (fun i -> `Float expected.(i)) kept)
        (List.map (fun i -> actual.(i)) kept))

(* [k] compiled for [r] and run on [d], its buffers of a type [r] emulates
   passed and read back as their bits. *)
let compiled_on d (r : Renderer.t) k =
  let prg = compiled_for r k in
  let kernel = buffer_dtypes (Ops.toposort ~calls:Enter k)
  and program = buffer_dtypes (Shape.kernel_params prg) in
  fun buffers ->
    read_back ~kernel ~program (Run.on d prg (stored ~kernel ~program buffers))

let on_host k = (None, compiled_on Rig.host (Lazy.force host) k)

(* [k] compiled for arm64 at [arch] and run on this machine's host, which runs
   it where the host is arm64 with each feature [arch] names and compiles
   ([Clang.here]). *)
let on_arm64 arch k =
  let features = List.tl (String.split_on_char '+' (Rig.arch Rig.host)) in
  if Rig.instruction_set Rig.host <> "arm64" then
    skip ~reason:"not an arm64 host" ();
  (match String.split_on_char ',' arch with
  | _ :: _ :: needs when List.for_all (fun f -> List.mem f features) needs -> ()
  | _ -> skip ~reason:("the host does not run " ^ arch) ());
  Clang.here arch;
  let r = Cstyle.clang (target "CPU" "CLANG" arch) in
  (None, compiled_on Rig.host r k)

(* The GPUs the law runs on, each opened once, at its first case, and skipping
   it without one or without its compiler, and whether it flushes subnormals. *)
let gpus =
  let opened opener = lazy (Rig.open_ opener) in
  [
    ("Metal", opened (Rig_metal.gpu 0), true);
    ("CUDA", opened (Rig_cuda.gpu 0), false);
    ("NV", opened (Rig_nv_nvidia.gpu 0), false);
    ("AMD", opened (Rig_amd_amdgpu.gpu 0), false);
  ]

(* The device of [gpu] and its renderer, or a skip without them. *)
let opened_gpu (_, device, _) =
  match Lazy.force device with
  | Error why -> skip ~reason:why ()
  | Ok d -> (
      match Tolk_engine.renderer d with
      | r -> (d, r)
      | exception Failure why -> skip ~reason:why ())

let on_narrow_gpu ((_, _, flushes) as gpu) f k =
  let d, r = opened_gpu gpu in
  ((if flushes then Some (Float.ldexp 1. f.emin) else None), compiled_on d r k)

let narrow_multiply_adds =
  let widths = [ 1; 4; 8 ] in
  let on f =
    group "on the host" (List.map (muladd_rounds_once f on_host) widths)
    :: List.map
         (fun arch ->
           group ("on the host at " ^ arch)
             (List.map (muladd_rounds_once f (on_arm64 arch)) widths))
         [ "arm64,generic"; "arm64,generic,fp16" ]
    @ List.map
        (fun ((kind, _, _) as gpu) ->
          group ("on " ^ kind)
            (List.map (muladd_rounds_once f (on_narrow_gpu gpu f)) widths))
        gpus
  in
  group "a multiply-add of narrow floats rounds once"
    [
      group "of halves" (on float16s);
      group "of bfloat16s" (on bfloat16s);
      group "of float8 e5m2s" (on e5m2s);
      group "of float8 e5m2fnuzs" (on e5m2fnuzs);
      group "of float8 e4m3s" (on e4m3s);
      group "of float8 e4m3fnuzs" (on e4m3fnuzs);
    ]

(* Under a Clang without vector square roots and multiply-adds: these tests run
   in a process of their own, where CC names a script that runs Clang as one
   before 17 sees a kernel, [__has_builtin] false for every builtin and each of
   the two named as a function no object defines. A kernel that computes on
   vectors with the builtins compiles only through the overloads its source
   names in their place, and writes what its kernel writes: of floats (matmul,
   linearizer_fail_1), of halves (half_math, and multiply-adds of halves at an
   arm64 with FP16, which computes them as halves; x86_64 emulates them without
   a multiply-add) and of doubles. *)
let without_elementwise =
  let host_shell name f =
    test name (fun () ->
        if Sys.win32 then skip ~reason:"CC is a shell script" ();
        f ())
  in
  (* Sums of integers below 2^11 are exact in a double, so the vector and the
     lanes agree whatever order the lanes add in. *)
  let rows = 8 and n = 8 in
  let a = Array.init (rows * n) (fun j -> Float.of_int ((j mod 7) + 1)) in
  let b = Array.init n (fun k -> Float.of_int (k + 1)) in
  let roots =
    Array.init rows (fun i ->
        let s = ref 0. in
        for k = 0 to n - 1 do
          s := !s +. (a.((i * n) + k) *. b.(k))
        done;
        `Float (Float.sqrt !s))
  in
  let shell_only run k =
    if Sys.win32 then skip ~reason:"CC is a shell script" ();
    run k
  in
  tag "no-elementwise"
  @@ group "under a Clang without elementwise builtins"
       (List.map
          (fun name -> host_shell name (runs_as_interpreted name))
          [ "matmul"; "linearizer_fail_1"; "half_math" ]
       @ [
           group "a multiply-add of halves rounds once, at arm64,generic,fp16"
             [
               muladd_rounds_once float16s
                 (shell_only (on_arm64 "arm64,generic,fp16"))
                 4;
             ];
           host_shell "a square root of a sum of products of doubles" (fun () ->
               let prg =
                 Codegen.to_program
                   (matvec ~dt:Float64 ~finish:Ops.sqrt ~rows n)
                   (Lazy.force host_clang)
               in
               contains ~sub:"__builtin_elementwise_fma(" (source prg);
               contains ~sub:"__builtin_elementwise_sqrt(" (source prg);
               let out =
                 Run.on_host prg [ (1, float_values a); (2, float_values b) ]
               in
               equal (array Dtypes.value) roots (List.assoc 0 out));
           (* [(1 + e) (1 - e) - 1] for [e = k 2^-30] is [-k^2 2^-60] rounded
              once; through a double product, whose [1 - k^2 2^-60] rounds to
              [1], it is [0], and through floats, whose [1 + e] is [1], [0]
              too. *)
           host_shell "a multiply-add of doubles rounds once" (fun () ->
               let e k = Float.ldexp (Float.of_int k) (-30) in
               let lanes = 8 in
               let column f = Array.init lanes (fun j -> `Float (f (j + 1))) in
               let prg =
                 Codegen.to_program
                   (narrow_muladd Float64 ~lanes:4 lanes)
                   (Lazy.force host_clang)
               in
               contains ~sub:"__builtin_elementwise_fma(" (source prg);
               let out =
                 Run.on_host prg
                   [
                     (1, column (fun k -> 1. +. e k));
                     (2, column (fun k -> 1. -. e k));
                     (3, column (fun _ -> -1.));
                   ]
               in
               equal (array Dtypes.value)
                 (column (fun k -> -.Float.ldexp (Float.of_int (k * k)) (-60)))
                 (List.assoc 0 out));
         ])

(* Gated loads

   A kernel of [waves] workgroups of [wave] threads, thread [t] being thread [l]
   of workgroup [w], reads [a] where a gate holds and takes 7 where it fails,
   storing each value as a float32, in one of seven ways: - [Uniform n]: [out0[t
   * trips + k] = g ? a[w + k] : 7] for each trip [k] of a loop over [a] of [n]
   elements, where [g] holds when [on[t]] is not 0 and [w + k] indexes [a]:
   scalar loads at an address every thread of a workgroup shares, of its
   workgroup's id and the loop's variable, under a gate each thread holds; -
   [Paged n]: [out0[t * trips + k] = g ? a[iw[w] + k] : 7], [g] as for
   [Uniform]: scalar loads in a loop at an address a workgroup shares, read from
   memory, as a page table gives; - [Fixed n]: [out0[t] = g ? a[w] : 7], where
   [g] holds when [on[t]] is not 0 and [w] indexes [a]: a scalar load at an
   address a workgroup shares, outside any loop; - [Gather n]: [out0[t] = g0 ?
   a[ix[t]] : 7] and [out1[t] = g1 ? a[iw[w]] : 7] over [a] of [n] elements,
   where [g0] holds when [on[t]] is not 0 and [ix[t]] indexes [a], and [g1] when
   [on[t]] is not 0 and [iw[w]] indexes [a]: scalar loads at an address loaded
   from memory; - [Shifted]: [out0[t] = g ? a[t - 1] : 7], where [g] holds when
   [on[t]] is not 0 and [t] is not 0: scalar loads at an address of each
   thread's id; - [Rows lanes]: [out0[e] = on[e / lanes] ? a[e] : 7] over the
   [lanes] elements [e] of each thread, which a GPU loads as vectors where [a]'s
   phase lets it; - [Shared]: each thread stores [a[t]] in workgroup memory [s],
   and [out0[t] = g0 ? s[ix[t]] : 7] and [out1[t] = g1 ? s[iw[w]] : 7] read it
   back, the gates as for [Gather] over the workgroup's [wave] elements. [a]
   lies [phase] bytes past a multiple of 16. On a GPU a workgroup is one wave;
   on the host both ranges are loops. *)

module Gated_loads = struct
  let wave = 32
  let waves = 4
  let threads = waves * wave
  let trips = 2

  type access =
    | Uniform of int
    | Paged of int
    | Fixed of int
    | Gather of int
    | Shifted
    | Rows of int
    | Shared

  let size = function
    | Uniform n | Paged n | Fixed n | Gather n -> n
    | Rows lanes -> threads * lanes
    | Shifted | Shared -> threads

  let pp_access ppf = function
    | Uniform n -> Format.fprintf ppf "at one address of %d elements" n
    | Paged n -> Format.fprintf ppf "at one loaded address of %d elements" n
    | Fixed n ->
        Format.fprintf ppf "at one address of %d elements, outside a loop" n
    | Gather n -> Format.fprintf ppf "gathered from %d elements" n
    | Shifted -> Format.fprintf ppf "at each thread's id"
    | Rows lanes -> Format.fprintf ppf "%d lanes a thread" lanes
    | Shared -> Format.fprintf ppf "from workgroup memory"

  (* A kernel's buffers take slots from 0, in the order [out0], [out1], [a],
     [on], [ix], [iw], less those it does not use. *)
  let slot access b =
    let used =
      match access with
      | Uniform _ | Fixed _ | Shifted | Rows _ -> [ `Out0; `A; `On ]
      | Paged _ -> [ `Out0; `A; `On; `Iw ]
      | Gather _ | Shared -> [ `Out0; `Out1; `A; `On; `Ix; `Iw ]
    in
    Option.get (List.find_index (( = ) b) used)

  let outputs = function
    | Uniform _ | Paged _ -> threads * trips
    | Rows lanes -> threads * lanes
    | Fixed _ | Gather _ | Shifted | Shared -> threads

  let kernel dt ~phase access (outer, inner) =
    let param ?phase b dt n =
      Shape.param ?phase ~shape:[ Int n ] (slot access b) dt
    in
    let span = match access with Rows lanes -> lanes | _ -> 1 in
    let out0 = param `Out0 Float32 (outputs access) in
    let a = param ~phase `A dt (size access) and on = param `On Int32 threads in
    let out1 () = param `Out1 Float32 threads in
    let ix () = param `Ix Int32 threads and iw () = param `Iw Int32 waves in
    let w = Ops.range ~axis_type:outer (Int waves) [ 0 ] in
    let l = Ops.range ~axis_type:inner (Int (wave * span)) [ 1 ] in
    let row = wave * span in
    let open Ops.O in
    let on_at t = Ops.index on [ t ] <> int 0 in
    let inside i n = (i >= int 0) land (i < int n) in
    let take g x i =
      let read = Ops.index x [ Shape.valid i g ] in
      Ops.cast (Ops.where g read (Ops.cast (int 7) dt)) Float32
    in
    let store x i v = Ops.store (Ops.index x [ i ]) v in
    let t = (w * int wave) + l in
    let body =
      match access with
      | Uniform n ->
          let k = Ops.range ~axis_type:Loop (Int trips) [ 2 ] in
          let i = w + k in
          let v = take (on_at t land inside i n) a i in
          Ops.end_ (store out0 ((t * int trips) + k) v) [ k ]
      | Paged n ->
          let k = Ops.range ~axis_type:Loop (Int trips) [ 2 ] in
          let i = Ops.index (iw ()) [ w ] + k in
          let v = take (on_at t land inside i n) a i in
          Ops.end_ (store out0 ((t * int trips) + k) v) [ k ]
      | Fixed n -> store out0 t (take (on_at t land inside w n) a w)
      | Gather n ->
          let i0 = Ops.index (ix ()) [ t ] and i1 = Ops.index (iw ()) [ w ] in
          Ops.group
            [
              store out0 t (take (on_at t land inside i0 n) a i0);
              store (out1 ()) t (take (on_at t land inside i1 n) a i1);
            ]
      | Shifted ->
          let i = t - int 1 in
          store out0 t (take (on_at t land (t > int 0)) a i)
      | Rows lanes ->
          let e = (w * int row) + l in
          store out0 e (take (on_at (e // int lanes)) a e)
      | Shared ->
          let s = Shape.alloc ~slot:10 ~addrspace:Local [ Int wave ] dt in
          let s = Ops.after s [ store s l (Ops.index a [ t ]) ] in
          let i0 = Ops.index (ix ()) [ t ] and i1 = Ops.index (iw ()) [ w ] in
          Ops.group
            [
              store out0 t (take (on_at t land inside i0 wave) s i0);
              store (out1 ()) t (take (on_at t land inside i1 wave) s i1);
            ]
    in
    (* The lanes split off the last axis: the thread's, or on the host the one
       both loops merge into. *)
    let opts_to_apply =
      let axis = if outer = Ops.Axis_type.Weak then 0 else 1 in
      match access with
      | Rows lanes ->
          [ Opt.Split { axis; amount = lanes; target = Upcast; top = false } ]
      | Uniform _ | Paged _ | Fixed _ | Gather _ | Shifted | Shared -> []
    in
    Ops.sink
      ~kernel:(Ops.kernel_info ~opts_to_apply ())
      [ Ops.end_ body [ w; l ] ]

  (* The loads of [access] lowered for AMD's [arch]. *)
  let hip_loads arch dt ~phase access =
    let r = renderer_for (target "AMD" "HIP" arch) in
    let k = kernel dt ~phase access Ops.Axis_type.(Global, Local) in
    List.filter (is Load) (Ops.src (Ops.nth (Codegen.to_program k r) 1))

  (* A load keeps its gate while it has its alternative and gate as sources. *)
  let gated u = List.length (Ops.src u) = 3

  (* The loads of [access]'s [a] among [loads]. *)
  let of_a access loads =
    let a = slot access `A in
    List.filter
      (fun u ->
        match Ops.arg (Ops.buf_uop (Ops.nth u 0)) with
        | Param p -> p.slot = a
        | _ -> false)
      loads

  (* The thread ids a load's address computes from: hardware indices other than
     a workgroup's. What an after only orders is no part of an address, and a
     loop's count is the same for each thread in it. *)
  let thread_ids load =
    let rec ids u =
      match (Ops.op u, Ops.arg u) with
      | Special, String s when not (String.starts_with ~prefix:"gidx" s) ->
          [ s ]
      | Range, _ -> []
      | After, _ -> ids (Ops.nth u 0)
      | _ -> List.concat_map ids (Ops.src u)
    in
    ids (Ops.nth load 0)

  (* Where its gate fails, a vector load of [a] at index 0 would read [a]'s
     first [lanes] elements, which [a] may not hold, and off its phase the
     vector would not start where [a]'s vectors start. *)
  let vectors_keep_gates (arch, dt, lanes, phase) =
    let vectors =
      List.filter
        (fun u -> Shape.max_numel u > 1)
        (hip_loads arch dt ~phase (Rows lanes))
    in
    less ~msg:"vector loads" int ~than:(List.length vectors) 0;
    equal ~msg:"widths of the vector loads read ungated" (list int) []
      (List.map Shape.max_numel (List.filter (fun u -> not (gated u)) vectors))

  (* Read ungated, the loads of a gather issue together and hold their addresses
     and values at once, which a kernel short of registers spills. *)
  let divergent_keep_gates (arch, dt, access) =
    let loads = hip_loads arch dt ~phase:0 access in
    less ~msg:"gated loads" int ~than:(List.length (List.filter gated loads)) 0

  (* Ungated, a load whose address a workgroup shares issues with the other
     loads of its loop's trip; its address stays the workgroup's where the gate,
     which each thread holds, fails. *)
  let shared_lose_gates (arch, dt, phase, access) =
    let loads = of_a access (hip_loads arch dt ~phase access) in
    less ~msg:"loads of a" int ~than:(List.length loads) 0;
    equal ~msg:"gated loads of a" int 0 (List.length (List.filter gated loads));
    equal ~msg:"thread ids in the addresses of a" (list string) []
      (List.concat_map thread_ids loads)

  (* Before gfx12, no device has timed the rule: each load keeps its gate. *)
  let before_gfx12_keep_gates (arch, dt, phase, access) =
    let loads = of_a access (hip_loads arch dt ~phase access) in
    less ~msg:"loads of a" int ~than:(List.length loads) 0;
    equal ~msg:"ungated loads of a" int 0
      (List.length (List.filter (fun u -> not (gated u)) loads))

  (* Outside a loop, a load has no trip's loads to issue with, and read ungated
     at the kernel's start its value would hold a register to its use. *)
  let outside_loops_keep_gates (arch, dt, access) =
    let loads = of_a access (hip_loads arch dt ~phase:0 access) in
    less ~msg:"loads of a" int ~than:(List.length loads) 0;
    equal ~msg:"ungated loads of a" int 0
      (List.length (List.filter (fun u -> not (gated u)) loads))

  let on_amd =
    let archs = [ "gfx1100"; "gfx1201" ] in
    let shared arch =
      Dtype.
        [
          (arch, Float32, 0, Uniform 2);
          (arch, Bfloat16, 8, Uniform 5);
          (arch, Uint8, 1, Uniform 5);
          (arch, Float32, 0, Paged 5);
          (arch, Bfloat16, 2, Paged 5);
        ]
    in
    let id (arch, dt, access) =
      Format.asprintf "%s, %a, %a" arch Dtype.pp dt pp_access access
    in
    group
      "on AMD, a gated load in a loop is read ungated on gfx12 where a \
       workgroup shares its address"
      [
        cases "a vector load keeps its gate"
          ~id:(fun (arch, dt, lanes, phase) ->
            Format.asprintf "%s, %a, %d lanes at phase %d" arch Dtype.pp dt
              lanes phase)
          (List.concat_map
             (fun arch ->
               Dtype.
                 [
                   (arch, Float32, 4, 0);
                   (arch, Float32, 4, 8);
                   (arch, Bfloat16, 4, 0);
                   (arch, Bfloat16, 4, 8);
                 ])
             archs)
          vectors_keep_gates;
        cases "a load at an address of a thread's id keeps its gate" ~id
          (List.concat_map
             (fun arch ->
               Dtype.
                 [
                   (arch, Bfloat16, Gather 37);
                   (arch, Float16, Shared);
                   (arch, Float32, Shifted);
                 ])
             archs)
          divergent_keep_gates;
        cases "a load at a shared address outside any loop keeps its gate" ~id
          (List.concat_map
             (fun arch ->
               Dtype.[ (arch, Float32, Fixed 5); (arch, Bfloat16, Fixed 5) ])
             archs)
          outside_loops_keep_gates;
        cases
          "a scalar load in a loop at a shared address does not, and its \
           address stays shared under a thread's gate"
          ~id:(fun (arch, dt, phase, access) ->
            Format.asprintf "%s at phase %d" (id (arch, dt, access)) phase)
          (shared "gfx1201") shared_lose_gates;
        cases "on gfx1100 the same load keeps its gate"
          ~id:(fun (arch, dt, phase, access) ->
            Format.asprintf "%s at phase %d" (id (arch, dt, access)) phase)
          (shared "gfx1100") before_gfx12_keep_gates;
      ]

  (* A wave's lanes: all on, all off, or each drawn. *)
  let wave_lanes =
    Gen.(
      bind (int_range 0 2) (function
        | 0 -> constant (Array.make wave false)
        | 1 -> constant (Array.make wave true)
        | _ -> array ~size:(constant wave) bool))

  (* An access, [a]'s phase, then [on], [ix], [iw] and [a]: indices from one
     below what they index to one past it, a page's first index from [trips]
     below, so that as many pages start below [a] as end past it, elements from
     1 to 100, which every type holds. Where [a]'s phase does not change how it
     is read, at a thread's id or from workgroup memory, it lies on a 16-byte
     boundary. *)
  let draw dt ~shared =
    let accesses =
      let shared = if shared then [ Shared ] else [] in
      [
        Uniform 1;
        Uniform 5;
        Paged 5;
        Fixed 5;
        Gather 1;
        Gather 37;
        Shifted;
        Rows 2;
        Rows 4;
      ]
      @ shared
    in
    let phases = List.sort_uniq compare [ 0; Dtype.itemsize dt; 8 ] in
    let pp ppf (access, phase, _) =
      Format.fprintf ppf "%a, [a] at phase %d" pp_access access phase
    in
    Gen.(
      with_pp pp
        (bind (of_list accesses) (fun access ->
             let phase =
               match access with
               | Shifted | Shared -> constant 0
               | Uniform _ | Paged _ | Fixed _ | Gather _ | Rows _ ->
                   of_list phases
             in
             let n = size access in
             let indexed = match access with Shared -> wave | _ -> n in
             let first = match access with Paged _ -> -trips | _ -> -1 in
             map
               (fun (phase, data) -> (access, phase, data))
               (pair phase
                  (quad
                     (map Array.concat (list ~size:(constant waves) wave_lanes))
                     (array ~size:(constant threads) (int_range (-1) indexed))
                     (array ~size:(constant waves) (int_range first indexed))
                     (array ~size:(constant n) (int_range 1 100)))))))

  (* A case of [access] at [phase]: every third thread's gate off, indices from
     one below what they index to one past it, a page starting [trips] below [a]
     and one ending past it. The examples hold the covers a draw reaches least
     often: a page below [a] and past its end, vectors on a 16-byte boundary,
     one element, a load outside any loop, at each thread's id and from
     workgroup memory. *)
  let example access phase =
    let n = size access in
    let indexed = match access with Shared -> wave | _ -> n in
    let on = Array.init threads (fun t -> t mod 3 <> 0) in
    let ix = Array.init threads (fun t -> (t mod (indexed + 2)) - 1) in
    let iw = [| -trips; indexed - 1; 0; 1 |] in
    let a = Array.init n (fun i -> 1 + (i mod 100)) in
    (access, phase, (on, ix, iw, a))

  let examples ~shared =
    List.map
      (fun access -> example access 0)
      ([ Paged 5; Rows 2; Uniform 1; Fixed 5; Shifted ]
      @ if shared then [ Shared ] else [])

  (* What the kernel stores where it reads [a]. *)
  let expected access (on, ix, iw, a) =
    let pick g i = if g then `Float (float_of_int a.(i)) else `Float 7. in
    let inside n i = i >= 0 && i < n in
    match access with
    | Uniform n ->
        let at e =
          let t = e / trips in
          let i = (t / wave) + (e mod trips) in
          pick (on.(t) && inside n i) i
        in
        [ (`Out0, Array.init (threads * trips) at) ]
    | Paged n ->
        let at e =
          let t = e / trips in
          let i = iw.(t / wave) + (e mod trips) in
          pick (on.(t) && inside n i) i
        in
        [ (`Out0, Array.init (threads * trips) at) ]
    | Fixed n ->
        let at t = pick (on.(t) && inside n (t / wave)) (t / wave) in
        [ (`Out0, Array.init threads at) ]
    | Gather n ->
        let at t i = pick (on.(t) && inside n i) i in
        [
          (`Out0, Array.init threads (fun t -> at t ix.(t)));
          (`Out1, Array.init threads (fun t -> at t iw.(t / wave)));
        ]
    | Shifted ->
        let at t = pick (on.(t) && t > 0) (t - 1) in
        [ (`Out0, Array.init threads at) ]
    | Rows lanes ->
        let at e = pick on.(e / lanes) e in
        [ (`Out0, Array.init (threads * lanes) at) ]
    | Shared ->
        let at t i = pick (on.(t) && inside wave i) ((t / wave * wave) + i) in
        [
          (`Out0, Array.init threads (fun t -> at t ix.(t)));
          (`Out1, Array.init threads (fun t -> at t iw.(t / wave)));
        ]

  let covers access phase (on, ix, iw, _) ~shared =
    let n = size access in
    let gates f w = List.init wave (fun l -> f ((w * wave) + l)) in
    let some_wave p = List.exists p (List.init waves Fun.id) in
    let all_off gs = not (List.mem true gs) in
    let mixed gs = List.mem true gs && List.mem false gs in
    let uniform p = match access with Uniform _ -> some_wave p | _ -> false in
    let gather p = match access with Gather _ -> some_wave p | _ -> false in
    let at_trip k t = on.(t) && (t / wave) + k < n in
    let at_thread t = on.(t) && ix.(t) >= 0 && ix.(t) < n in
    let at_workgroup t = on.(t) && iw.(t / wave) >= 0 && iw.(t / wave) < n in
    cover "a load at one address whose every gate in a wave fails"
      (uniform (fun w -> all_off (gates (at_trip 0) w)));
    cover "a load at one address whose gates in a wave differ"
      (uniform (fun w -> mixed (gates (at_trip 0) w)));
    cover "a load at one address of one element" (access = Uniform 1);
    cover "a load at one address off a 16-byte boundary"
      (match access with Uniform _ -> phase <> 0 | _ -> false);
    let paged p = match access with Paged _ -> some_wave p | _ -> false in
    cover "a load at one loaded address below [a], its gate failing"
      (paged (fun w -> iw.(w) < 0));
    cover "a load at one loaded address past [a]'s end, its gate failing"
      (paged (fun w -> iw.(w) + trips > n));
    cover "a load at one address outside any loop"
      (match access with Fixed _ -> true | _ -> false);
    cover "a gather whose every gate in a wave fails"
      (gather (fun w -> all_off (gates at_thread w)));
    cover "a gather whose gates in a wave differ"
      (gather (fun w -> mixed (gates at_thread w)));
    cover "a gather at one address whose every gate in a wave fails"
      (gather (fun w -> all_off (gates at_workgroup w)));
    cover "a gather at one address whose gates in a wave differ"
      (gather (fun w -> mixed (gates at_workgroup w)));
    cover "a load at each thread's id" (access = Shifted);
    cover "vectors on a 16-byte boundary"
      (match access with Rows _ -> phase = 0 | _ -> false);
    cover "vectors off a 16-byte boundary"
      (match access with Rows _ -> phase <> 0 | _ -> false);
    if shared then cover "a gather from workgroup memory" (access = Shared)

  (* [run k] compiles the kernel [k] for a device and is its run on buffers,
     compiled once per access and phase. *)
  let takes_where_gated dt ~shared run =
    let compiled = Hashtbl.create 8 in
    let program access phase =
      match Hashtbl.find_opt compiled (access, phase) with
      | Some p -> p
      | None ->
          let p = run (kernel dt ~phase access) in
          Hashtbl.add compiled (access, phase) p;
          p
    in
    let ints xs = Array.map (fun x -> `Int (Bigint.of_int x)) xs in
    prop ~count:200 ~examples:(examples ~shared) (Dtype.name dt)
      (draw dt ~shared) (fun (access, phase, ((on, ix, iw, a) as data)) ->
        covers access phase data ~shared;
        let elements =
          if Dtype.is_float dt then
            Array.map (fun x -> `Float (float_of_int x)) a
          else ints a
        in
        let on = ints (Array.map Bool.to_int on) in
        let inputs =
          match access with
          | Gather _ | Shared ->
              [ (`A, elements); (`On, on); (`Ix, ints ix); (`Iw, ints iw) ]
          | Paged _ -> [ (`A, elements); (`On, on); (`Iw, ints iw) ]
          | Uniform _ | Fixed _ | Shifted | Rows _ ->
              [ (`A, elements); (`On, on) ]
        in
        let at = slot access in
        let out =
          program access phase (List.map (fun (b, v) -> (at b, v)) inputs)
        in
        List.iter
          (fun (b, values) ->
            equal
              ~msg:(if b = `Out0 then "out0" else "out1")
              (array Dtypes.value) values
              (List.assoc (at b) out))
          (expected access data))

  let law =
    let types = Dtype.[ Float32; Bfloat16; Float16; Uint8 ] in
    let on ~shared run =
      List.map (fun dt -> takes_where_gated dt ~shared run) types
    in
    let on_host k =
      compiled_on Rig.host (Lazy.force host) (k Ops.Axis_type.(Weak, Weak))
    in
    let on_gpu gpu k =
      let d, r = opened_gpu gpu in
      compiled_on d r (k Ops.Axis_type.(Global, Local))
    in
    group "a gated load takes its alternative where its gate fails"
      (group "on the host" (on ~shared:false on_host)
      :: List.map
           (fun ((kind, _, _) as gpu) ->
             group ("on " ^ kind) (on ~shared:true (on_gpu gpu)))
           gpus)
end

(* Reductions that share a range *)

(* [out[0]] is a value over buffers of floats. *)
let reduced value =
  let out = Shape.param ~shape:[ Int 1 ] 0 Dtype.Float32 in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
    [ Ops.store (Ops.index out [ Ops.int 0 ]) value ]

(* [out[0] = max_{i,k} (a[k] + i) + sum_k a[k]] for [i] below 3 and [k] below 5:
   the two reductions close the range [k], the maximum within [i]'s loop and the
   sum alone, as a sum over [i] of a source that does not read [i] leaves it. No
   optimisation applies, so both stay loops. With [a[k] = k + 1], it is [(5 + 2)
   + 15]. *)

let max_and_sum () =
  let a = Shape.param ~shape:[ Int 5 ] 1 Dtype.Float32 in
  let i = Ops.range ~axis_type:Weak (Int 3) [ 0 ] in
  let k = Ops.range ~axis_type:Weak (Int 5) [ 1 ] in
  let a_k = Ops.index a [ k ] in
  let max = Ops.reduce (Ops.add a_k (Ops.cast i Float32)) Op.Max [ i; k ] in
  reduced (Ops.add max (Ops.reduce a_k Op.Add [ k ]))

(* A sum over rows and columns of each element's column sum and row sum: each of
   the two inner sums closes one of the outer's ranges and reads the other. *)
let sums_of_sums () =
  let row = Ops.range ~axis_type:Weak (Int 2) [ 0 ]
  and column = Ops.range ~axis_type:Weak (Int 3) [ 1 ] in
  let a = Shape.param ~shape:[ Int 6 ] 1 Dtype.Float32 in
  let x = Ops.index a [ Ops.O.((row * Ops.int 3) + column) ] in
  let sum x rs = Ops.reduce x Op.Add rs in
  let sums = Ops.add (sum x [ row ]) (sum x [ column ]) in
  reduced (sum sums [ row; column ])

(* The sum of a's elements, each times the sum of b's, and that of b's, each
   times the sum of a's: a loop over a comes after one over b, and one over b
   after one over a. *)
let sums_in_turns () =
  let i = Ops.range ~axis_type:Weak (Int 2) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 3) [ 1 ] in
  let read slot n r =
    Ops.index (Shape.param ~shape:[ Int n ] slot Dtype.Float32) [ r ]
  in
  let sum x r = Ops.reduce x Op.Add [ r ] in
  let a = read 1 2 i and b = read 2 3 j in
  reduced (Ops.add (sum (Ops.mul a (sum b j)) i) (sum (Ops.mul b (sum a i)) j))

(* A loop over [r] around another over [r] that adds to a cell and reads nothing
   of the first: the graph holds the inner loop once, and it runs once. The
   outer stores [a]'s elements, over what the cell holds by then if it is
   [counted]. *)
let store_around_a_store ~counted =
  let r = Ops.range ~axis_type:Loop (Int 4) [ 0 ] in
  let param slot n = Shape.param ~shape:[ Int n ] slot Dtype.Int32 in
  let cell effects = Ops.index (Ops.after (param 2 1) effects) [ Ops.int 0 ] in
  let count = Ops.(add (cell [ r ]) (int ~dtype:Int32 1)) in
  let inner = Ops.end_ (Ops.store (cell [ r ]) count) [ r ] in
  let a_r = Ops.index (param 1 4) [ r ] in
  let stored = if counted then Ops.add (cell [ r; inner ]) a_r else a_r in
  let outer = Ops.store (Ops.index (param 0 4) [ r ]) stored in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
    [ Ops.end_ (Ops.group [ inner; outer ]) [ r ] ]

(* The sum of a's elements, and that of b's, each times the sum of c, which is
   over the same range and another. *)
let sum_beside_a_sum_over_more () =
  let r = Ops.range ~axis_type:Weak (Int 2) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 3) [ 1 ] in
  let read slot n i =
    Ops.index (Shape.param ~shape:[ Int n ] slot Dtype.Float32) [ i ]
  in
  let sum x rs = Ops.reduce x Op.Add rs in
  let c = sum (read 3 6 Ops.O.((r * Ops.int 3) + j)) [ r; j ] in
  reduced
    (Ops.add (sum (read 1 2 r) [ r ]) (sum (Ops.mul (read 2 2 r) c) [ r ]))

(* The sum over [i] of the sum of a's elements before [i], times the same of
   b's: the loop over [j < i] is in two loops over [i]. *)
let sums_before () =
  let i = Ops.range ~axis_type:Weak (Int 3) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Sym i) [ 1 ] in
  let sum x r = Ops.reduce x Op.Add [ r ] in
  let before slot =
    sum (Ops.index (Shape.param ~shape:[ Int 3 ] slot Dtype.Float32) [ j ]) j
  in
  reduced (sum (Ops.mul (before 1) (sum (before 2) i)) i)

(* The sum over [i] of two greatest values over [r]: of an element of c and the
   elements of a row that lanes add, and of an element of d in [i]'s row. The
   lanes add two rows of a register's worth at once, and the first row alone
   reads [i]: only the two together do. *)
let beside_a_row_of_lanes () =
  let i = Ops.range ~axis_type:Weak (Int 3) [ 0 ]
  and r = Ops.range ~axis_type:Weak (Int 5) [ 1 ] in
  let read slot n at =
    Ops.index (Shape.param ~shape:[ Int n ] slot Dtype.Float32) [ at ]
  in
  let row f = Shape.stack (List.init 4 f) in
  let lane l =
    let at k = Ops.int ((4 * l) + k) in
    Shape.stack
      [
        row (fun k -> read 1 24 Ops.O.((i * Ops.int 8) + at k));
        row (fun k -> read 2 8 (at k));
      ]
  in
  let rows = Shape.rop (Shape.stack [ lane 0; lane 1 ]) Op.Add [ 0 ] in
  let second k = Ops.index rows [ Ops.int 1; Ops.int k ] in
  let added = Ops.add (Ops.add (second 0) (second 1)) (second 2) in
  let most x = Ops.reduce x Op.Max [ r ] in
  let above = most (Ops.add added (read 3 5 r))
  and beside = most (read 4 15 Ops.O.((i * Ops.int 5) + r)) in
  reduced (Ops.reduce (Ops.add above beside) Op.Add [ i ])

(* The third of the trips of a loop over [r], [2], and that of [r + 1], [3],
   each of a stage in registers. *)
let staged_twice () =
  let r = Ops.range ~axis_type:Loop (Int 4) [ 0 ] in
  let opts : Ops.stage_opts =
    { device = None; addrspace = Reg; keep = Removable }
  in
  let third x =
    Ops.index (Ops.stage ~opts (Ops.cast x Dtype.Float32) [ r ]) [ Ops.int 2 ]
  in
  reduced (Ops.add (third r) (third Ops.O.(r + Ops.int 1)))

(* Left out are the shapes that the lowering does not combine in turn
   ({!Reductions.in_order}). The Trips suite draws those too, and holds a
   kernel's trips run as one to the same kernel's one by one. *)
let reductions_in_turn =
  let target = Kernel_calls.target_of_string "CUDA:CUDA:sm_89" in
  let isa = Toy.isa { general = 24; vector = 32 } in
  let ren =
    Renderer.variant ~name:"toy" ~isa (Cstyle.without_compiler target)
  in
  prop "reductions store what their trips combine to in turn, bit for bit"
    ~count:100 (Gen.such_that Reductions.in_order Reductions.drawn) (fun d ->
      Reductions.cover_shapes d;
      equal
        (list (pair int Dtypes.const))
        (Reductions.in_turn d) (Reductions.stored ren d))

let shared_ranges =
  let floats l = Array.of_list (List.map (fun x -> `Float x) l) in
  let ints l = Array.of_list (List.map (fun n -> `Int (Bigint.of_int n)) l) in
  let stores name kernel inputs outputs =
    let holds element =
      List.iter
        (fun (slot, expected) ->
          let stored = Array.mapi (fun i _ -> element slot i) expected in
          equal (array Dtypes.value) expected stored)
        outputs
    in
    group name
      [
        test "on the host" (fun () ->
            let prg = Codegen.to_program (kernel ()) (Lazy.force host) in
            let after = Run.on_host prg inputs in
            holds (fun slot i -> (List.assoc slot after).(i)));
        test "in vectors that tolk fills" (fun () ->
            let ren = Toy.renderer { general = 24; vector = 32 } in
            let lines =
              Ops.src (Ops.nth (Codegen.linearize (kernel ()) ren) 1)
            in
            let after = List.rev (Toy.run ~inputs lines) in
            holds (fun slot i ->
                let is_one (s : Toy.store) = s.slot = slot && s.element = i in
                (List.find is_one after).value));
      ]
  in
  let d = (0, ints [ 0; 0; 0; 0 ]) and a = (1, ints [ 1; 2; 3; 4 ]) in
  let c = (2, ints [ 0 ]) in
  group "reductions that share a range"
    [
      reductions_in_turn;
      stores
        "each of two sums in a third closes one of its ranges and reads one"
        sums_of_sums
        [ (1, floats [ 1.; 2.; 3.; 4.; 5.; 6. ]) ]
        [ (0, floats [ 105. ]) ];
      stores "each of two sums reads a sum over the other's range" sums_in_turns
        [ (1, floats [ 1.; 2. ]); (2, floats [ 3.; 4.; 5. ]) ]
        [ (0, floats [ 72. ]) ];
      stores "a range two reductions close at two depths runs as two loops"
        max_and_sum
        [ (1, floats [ 1.; 2.; 3.; 4.; 5. ]) ]
        [ (0, floats [ 22. ]) ];
      stores "a sum is beside one that reads a sum over its range and another"
        sum_beside_a_sum_over_more
        [
          (1, floats [ 1.; 2. ]);
          (2, floats [ 3.; 4. ]);
          (3, floats [ 1.; 2.; 3.; 4.; 5.; 6. ]);
        ]
        [ (0, floats [ 150. ]) ];
      stores "a loop bounded by a range runs in two loops over the range"
        sums_before
        [ (1, floats [ 1.; 2.; 3. ]); (2, floats [ 4.; 5.; 6. ]) ]
        [ (0, floats [ 52. ]) ];
      stores "a loop beside another reads a row of lanes" beside_a_row_of_lanes
        [
          (1, floats (List.init 24 float_of_int));
          (2, floats [ 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. ]);
          (3, floats [ 1.; 5.; 2.; 4.; 3. ]);
          (4, floats (List.init 15 float_of_int));
        ]
        [ (0, floats [ 114. ]) ];
      stores "two stages close one range" staged_twice [] [ (0, floats [ 5. ]) ];
      stores "a loop runs once in one over its range that it does not read"
        (fun () -> store_around_a_store ~counted:false)
        [ d; a; c ]
        [ (0, ints [ 1; 2; 3; 4 ]); (2, ints [ 4 ]) ];
      stores "a loop reads what one inside it over its range has stored"
        (fun () -> store_around_a_store ~counted:true)
        [ d; a; c ]
        [ (0, ints [ 5; 6; 7; 8 ]); (2, ints [ 4 ]) ];
    ]

(* Elements at places read under a gate

   Trips 4 to 7 each read a place and access the element there. The trips before
   them access neither. *)

let at_read_places dt ~scatters =
  let open Ops.O in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let at slot n dt i = Ops.index (Shape.param ~shape:[ Int n ] slot dt) [ i ] in
  let gated i = Shape.valid i (Ops.int 3 < r) in
  let place = gated (Ops.load (at 1 4 dt (gated (r - Ops.int 4))) []) in
  let out, from = if scatters then (place, r) else (r, place) in
  let store =
    Ops.store (at 0 8 Float32 out) (Ops.load (at 2 8 Float32 from) [])
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
    [ Ops.end_ store [ r ] ]

let read_places =
  cases "an element at a place read under the element's gate is"
    ~id:(fun (dt, scatters, _) ->
      Format.asprintf "%s at an %a"
        (if scatters then "stored" else "loaded")
        Dtype.pp dt)
    (List.concat_map
       (fun dt ->
         [
           (dt, false, [| 0.; 0.; 0.; 0.; 7.; 1.; 4.; 2. |]);
           (dt, true, [| 0.; 5.; 7.; 0.; 6.; 0.; 0.; 4. |]);
         ])
       Dtype.[ Int32; Int64 ])
    (fun (dt, scatters, expected) ->
      let kernel = at_read_places dt ~scatters in
      let prg = Codegen.to_program kernel (Lazy.force host) in
      let places = Array.map (fun i -> `Int (Bigint.of_int i)) [| 7; 1; 4; 2 |]
      and elements = Array.init 8 (fun i -> `Float (Float.of_int i))
      and zeros = Array.make 8 (`Float 0.) in
      let out = Run.on_host prg [ (0, zeros); (1, places); (2, elements) ] in
      equal (array Dtypes.value)
        (Array.map (fun x -> `Float x) expected)
        (List.assoc 0 out))

(* Lanes of an unrolled reduce

   When every lane of an unrolled reduce reads an Invalid index, the lanes are
   an Invalid expanded to their width, so each lane's gated load folds to zero
   and the reduce sums lanes of zeros. *)

let sums_zeros name x zero () =
  let row = row_named (name ^ "_clang") in
  let prg =
    under row (fun () -> Codegen.to_program (kernel row) (Lazy.force host))
  in
  equal (array Dtypes.value) [| zero |]
    (List.assoc 0 (Run.on_host prg [ (1, x) ]))

let lanes =
  group "lanes of an unrolled reduce"
    [
      test
        "a reduce whose lanes all read an Invalid index is rendered as recorded"
        (fun () -> writes_as_recorded (row_named "invalid_lanes_metal"));
      test "a reduce whose lanes all read an Invalid index sums to zero"
        (sums_zeros "invalid_lanes" [| `Float 1.; `Float 2. |] (`Float 0.));
      test "a sum of int8 lanes that all read an Invalid index is zero"
        (sums_zeros "invalid_lanes_int8"
           [| `Int Bigint.one; `Int Bigint.one |]
           (`Int Bigint.zero));
    ]

(* Vectors in programs *)

(* A bitcast of storage, as of a kernel's packed arguments, is a view of it, no
   operation on its elements. *)
let on_a_vector u =
  Ops.is_elementwise u
  && (not (List.mem (Ops.addrspace u) Dtype.[ Some Global; Some Local ]))
  && match Shape.shape_opt u with Some (_ :: _) -> true | _ -> false

let applies_no_elementwise_operation_to_a_vector row =
  equal (list Uops.uop) [] (List.filter on_a_vector (instructions row))

(* A renderer that computes on vectors takes an operation on one axis, each
   source a vector of its lanes or a scalar every lane reads. *)
let on_a_vector_of_lanes u =
  let lanes s =
    match Shape.shape_opt s with
    | Some [] -> true
    | Some l -> l = Shape.shape u
    | None -> false
  in
  on_a_vector u
  && (List.compare_length_with (Shape.shape u) 1 <> 0
     || not
          (List.for_all
             (fun s -> Ops.is_invalid (Ops.base s) || lanes s)
             (Ops.src u)))

let applies_operations_to_vectors_of_lanes row =
  equal (list Uops.uop) [] (List.filter on_a_vector_of_lanes (instructions row))

let computes_on_vectors row = (renderer_of_row row).vector_lanes > 1

let lanes_of u =
  let lanes = function Ops.Int n -> n | Ops.Sym _ -> 0 in
  List.fold_left (fun n d -> n * lanes d) 1 (Shape.shape u)

(* The elementwise operations on vectors among [uops]: each operation, its
   lanes, and how many vectors of those lanes compute it. *)
let vector_operations uops =
  let tally =
    List.filter_map
      (fun u -> if on_a_vector u then Some (Ops.op u, lanes_of u) else None)
      uops
  in
  List.map
    (fun k -> (fst k, snd k, List.length (List.filter (( = ) k) tally)))
    (List.sort_uniq compare tally)

let op_w = Testable.make ~pp:Op.pp ~equal:Op.equal

(* The lanes of the vector types a host source declares, each once. *)
let vector_types src =
  let key = "ext_vector_type(" in
  let rec go acc i =
    match String.index_from_opt src i 'e' with
    | None -> List.sort_uniq compare acc
    | Some j
      when j + String.length key <= String.length src
           && String.sub src j (String.length key) = key ->
        let k = j + String.length key in
        let close = String.index_from src k ')' in
        go (int_of_string (String.sub src k (close - k)) :: acc) close
    | Some j -> go acc (j + 1)
  in
  go [] 0

(* The host computes an operation of [n] lanes in vectors of at most 64: those
   of 64 lanes, then one of the rest, the last 65 as 33 and 32 where one lane
   would be left, as (lanes, count) pairs in the order [vector_operations]
   gives. *)
let host_lanes = 64

let host_vectors n =
  let k = n / host_lanes and r = n mod host_lanes in
  let whole k = List.init k (fun _ -> host_lanes) in
  let widths =
    if n <= host_lanes then [ n ]
    else if r = 1 then whole (k - 1) @ [ 33; 32 ]
    else whole k @ if r = 0 then [] else [ r ]
  in
  List.map
    (fun w -> (w, List.length (List.filter (( = ) w) widths)))
    (List.sort_uniq compare widths)

(* [prg] computes each of its elementwise operations on vectors once, as the
   vectors of at most 64 lanes of [n] ([host_vectors]), and its source declares
   no vector wider. *)
let in_vectors n prg =
  let ops = vector_operations (Ops.src (Ops.nth prg 1)) in
  greater ~msg:"operations on vectors" int ~than:0 (List.length ops);
  equal
    (list (triple op_w int int))
    (List.concat_map
       (fun o -> List.map (fun (l, c) -> (o, l, c)) (host_vectors n))
       (List.sort_uniq compare (List.map (fun (o, _, _) -> o) ops)))
    ops;
  equal (list int)
    (List.map fst (host_vectors n))
    (List.filter
       (fun l -> List.mem_assoc l (host_vectors n))
       (vector_types (source prg)));
  equal (list int) []
    (List.filter (fun l -> l > host_lanes) (vector_types (source prg)))

(* A sum of the two high nibbles of each pair of bytes, its output axis of 3
   upcast whole and its reduce unrolled: 6 lanes, added as 2 rows of 3. *)
let six_lanes_kernel () =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 3 ] 0 Uint8 in
  let x = Shape.param ~shape:[ Int 6 ] 1 Uint8 in
  let l = Ops.range ~axis_type:Weak (Int 3) [ 0 ] in
  let r = Ops.range ~axis_type:Weak (Int 2) [ 1 ] in
  let byte = Ops.index x [ (l * int 2) + r ] in
  let nibble = (byte lsr Ops.int ~dtype:Uint8 4) land Ops.int ~dtype:Uint8 15 in
  let sum = Ops.reduce nibble Op.Add [ r ] in
  let whole axis target = Opt.Split { axis; amount = 0; target; top = false } in
  let opts = [ whole 0 Upcast; whole 1 Upcast ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ (Ops.store (Ops.index out [ l ]) sum) [ l ] ]

(* A selection of [y - x] where [x] is below [y] and of [x] elsewhere, [x] of
   [rows * cols] float32 elements and [y] of [cols] that each row reads, upcast
   whole along both axes: a body of [rows * cols] lanes, as the host lorenz
   kernels upcast an axis of 3 whole by 16 or 8 lanes. *)
let rows_kernel rows cols =
  let n = rows * cols in
  let open Ops.O in
  let out = Shape.param ~shape:[ Int n ] 0 Float32 in
  let x = Shape.param ~shape:[ Int n ] 1 Float32 in
  let y = Shape.param ~shape:[ Int cols ] 2 Float32 in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int cols) [ 1 ] in
  let at = (i * int cols) + j in
  let a = Ops.index x [ at ] and b = Ops.index y [ j ] in
  let whole axis =
    Opt.Split { axis; amount = 0; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ whole 1; whole 0 ] ())
    [
      Ops.end_
        (Ops.store (Ops.index out [ at ]) (Ops.where (a < b) (b - a) a))
        [ i; j ];
    ]

let selects_rows rows cols () =
  let k = rows_kernel rows cols in
  let c = in_c k and prg = for_host k in
  in_vectors (rows * cols) c;
  let x = Array.init (rows * cols) (fun k -> Float.of_int ((k * 7 mod 11) - 5))
  and y = Array.init cols (fun k -> Float.of_int ((k * 5 mod 9) - 4)) in
  let expected =
    Array.mapi
      (fun k a -> if a < y.(k mod cols) then y.(k mod cols) -. a else a)
      x
  in
  equal (array Dtypes.value) (float_values expected)
    (List.assoc 0
       (Run.on_host prg [ (1, float_values x); (2, float_values y) ]))

(* A selection of [y - x] where [x] is below [y] and of [x] elsewhere, over [n]
   float32 elements upcast whole: a body of [n] lanes. *)
let lanes_kernel n =
  let open Ops.O in
  let param slot = Shape.param ~shape:[ Int n ] slot Float32 in
  let out = param 0 and x = param 1 and y = param 2 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let a = Ops.index x [ i ] and b = Ops.index y [ i ] in
  let whole =
    Opt.Split { axis = 0; amount = 0; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ whole ] ())
    [
      Ops.end_
        (Ops.store (Ops.index out [ i ]) (Ops.where (a < b) (b - a) a))
        [ i ];
    ]

(* Each operation of the selection computes the vectors of at most 64 lanes of
   [n] ([host_vectors]), and no lane of the selection apart. *)
let selects_lanes n () =
  let k = lanes_kernel n in
  let c = in_c k and prg = for_host k in
  let uops = Ops.src (Ops.nth c 1) in
  in_vectors n c;
  equal (list op_w)
    Op.[ Cmplt; Sub; Where ]
    (List.sort_uniq compare
       (List.map (fun (o, _, _) -> o) (vector_operations uops)));
  let apart u =
    Ops.is_elementwise u
    && Shape.shape_opt u = Some []
    && List.mem (Ops.dtype u) Dtype.[ Float32; Bool ]
  in
  equal (list Uops.uop) [] (List.filter apart uops);
  let x = Array.init n (fun k -> Float.of_int ((k * 7 mod 11) - 5))
  and y = Array.init n (fun k -> Float.of_int ((k * 5 mod 9) - 4)) in
  let expected = Array.map2 (fun a b -> if a < b then b -. a else a) x y in
  equal (array Dtypes.value) (float_values expected)
    (List.assoc 0
       (Run.on_host prg [ (1, float_values x); (2, float_values y) ]))

(* A step of [rows * cols] float32 lanes that a flag per column holds: where
   [y], the column's flag, is below 1 in square, [x * x - 3] twice, and [x]
   elsewhere, both axes upcast whole, as a loop of [cols] lanes over [rows]
   values whose lanes stop apart computes its steps. The flag's comparison is
   computed on the [cols] lanes and broadcast across the rows. *)
let held_kernel rows cols =
  let n = rows * cols in
  let open Ops.O in
  let out = Shape.param ~shape:[ Int n ] 0 Float32 in
  let x = Shape.param ~shape:[ Int n ] 1 Float32 in
  let y = Shape.param ~shape:[ Int cols ] 2 Float32 in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int cols) [ 1 ] in
  let at = (i * int cols) + j in
  let a = Ops.index x [ at ] and flag = Ops.index y [ j ] in
  let held = flag * flag < float 1. in
  let step v = (v * v) - float 3. in
  let once = Ops.where held (step a) a in
  let twice = Ops.where held (step once) once in
  let whole axis =
    Opt.Split { axis; amount = 0; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ whole 1; whole 0 ] ())
    [ Ops.end_ (Ops.store (Ops.index out [ at ]) twice) [ i; j ] ]

(* Each operation of the steps computes the vectors of at most 64 lanes of all
   lanes ([host_vectors]), the flag's one vector of the columns' lanes, and no
   lane apart: a selection by a flag broadcast across lanes keeps the operations
   after it on vectors. *)
let holds_lanes rows cols () =
  let n = rows * cols in
  let k = held_kernel rows cols in
  let c = in_c k and prg = for_host k in
  let uops = Ops.src (Ops.nth c 1) in
  let apart u =
    Ops.is_elementwise u
    && Shape.shape_opt u = Some []
    && List.mem (Ops.dtype u) Dtype.[ Float32; Bool ]
    && not (Ops.op u = Op.Cast && Ops.op (Ops.nth u 0) = Op.Const)
  in
  equal (list Uops.uop) [] (List.filter apart uops);
  let vectors (o, n, count) =
    List.map (fun (l, c) -> (o, l, c * count)) (host_vectors n)
  in
  equal
    (list (triple op_w int int))
    (List.sort compare
       (List.concat_map vectors
          Op.
            [
              (Mul, cols, 1);
              (Cmplt, cols, 1);
              (Mul, n, 2);
              (Add, n, 2);
              (Where, n, 2);
            ]))
    (vector_operations uops);
  let x = Array.init n (fun k -> Float.of_int ((k * 7 mod 11) - 5) /. 2.)
  and y = Array.init cols (fun k -> Float.of_int ((k * 5 mod 9) - 4) /. 2.) in
  let step v = (v *. v) -. 3. in
  let expected =
    Array.mapi
      (fun k a ->
        let flag = y.(k mod cols) in
        if flag *. flag < 1. then step (step a) else a)
      x
  in
  equal (array Dtypes.value) (float_values expected)
    (List.assoc 0
       (Run.on_host prg [ (1, float_values x); (2, float_values y) ]))

(* The square of [x] where [m] and not [l], two stored masks, and of [y]
   elsewhere, beside the mask they make, stored too, over [rows * cols] lanes,
   both axes upcast whole: every row reads [m], of [cols] elements. *)
let masked_kernel rows cols =
  let n = rows * cols in
  let open Ops.O in
  let param slot n dt = Shape.param ~shape:[ Int n ] slot dt in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int cols) [ 1 ] in
  let at slot dt = Ops.index (param slot n dt) [ (i * int cols) + j ] in
  let mask =
    Ops.index (param 4 cols Bool) [ j ] land Ops.logical_not (at 5 Bool)
  in
  let picked = Ops.where mask (at 2 Float32) (at 3 Float32) in
  let whole axis =
    Opt.Split { axis; amount = 0; target = Upcast; top = false }
  in
  let stores =
    [ Ops.store (at 0 Float32) (picked * picked); Ops.store (at 1 Bool) mask ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ whole 1; whole 0 ] ())
    [ Ops.end_ (Ops.group stores) [ i; j ] ]

(* A mask read from memory is a vector as any other value read there: what it
   selects, and what is computed from that, stay on vectors. *)
let selects_by_masks (rows, cols) =
  let n = rows * cols in
  let k = masked_kernel rows cols in
  let c = in_c k and prg = for_host k in
  let apart u =
    Ops.is_elementwise u
    && Shape.shape_opt u = Some []
    && List.mem (Ops.dtype u) Dtype.[ Float32; Bool ]
  in
  equal (list op_w) []
    (List.map Ops.op (List.filter apart (Ops.src (Ops.nth c 1))));
  let m j = j mod 3 <> 0 and l k = k mod 5 = 1 in
  let x k = Float.of_int ((k * 7 mod 11) - 5)
  and y k = Float.of_int ((k * 5 mod 9) - 4) in
  let mask k = m (k mod cols) && not (l k) in
  let picked k = if mask k then x k else y k in
  let bools n f = Array.init n (fun k -> `Bool (f k)) in
  let written =
    Run.on_host prg
      [
        (2, float_values (Array.init n x));
        (3, float_values (Array.init n y));
        (4, bools cols m);
        (5, bools n l);
      ]
  in
  equal (array Dtypes.value)
    (float_values (Array.init n (fun k -> picked k *. picked k)))
    (List.assoc 0 written);
  let byte b = `Int (if b then Bigint.one else Bigint.zero) in
  equal ~msg:"the mask's bytes" (array Dtypes.value)
    (Array.init n (fun k -> byte (mask k)))
    (List.assoc 1 written)

(* [out[l] = table[max_k (x[l, k] ^ 5) & 15]] over 2 rows of 8 int64 values, [k]
   unrolled: an address that folds the lanes of a vector. *)
let folded_index_kernel () =
  let out = Shape.param ~shape:[ Int 2 ] 0 Float32 in
  let x = Shape.param ~shape:[ Int 16 ] 1 Int64 in
  let table = Shape.param ~shape:[ Int 16 ] 2 Float32 in
  let i64 n = Ops.const ~dtype:Int64 (`Int (Bigint.of_int n)) in
  let l = Ops.range ~axis_type:Weak (Int 2) [ 0 ] in
  let k = Ops.range ~axis_type:Weak (Int 8) [ 1 ] in
  let v = Ops.alu (Ops.index x [ Ops.O.((l * int 8) + k) ]) Op.Xor [ i64 5 ] in
  let greatest = Ops.alu (Ops.reduce v Op.Max [ k ]) Op.And [ i64 15 ] in
  let whole =
    Opt.Split { axis = 1; amount = 0; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ whole ] ())
    [
      Ops.end_
        (Ops.store (Ops.index out [ l ])
           (Ops.index table [ Ops.cast greatest Weak_int ]))
        [ l ];
    ]

let folds_into_an_address () =
  let prg = Codegen.to_program (folded_index_kernel ()) (Lazy.force host) in
  let apart u = Ops.op u = Op.Xor && Shape.shape_opt u = Some [] in
  equal (list op_w) []
    (List.map Ops.op (List.filter apart (Ops.src (Ops.nth prg 1))));
  (* [x ^ 5]'s greatest are 7, of [2], and 13, of [8]. *)
  let x = [ 0; 1; 2; 5; 4; 7; 1; 0; 5; 4; 8; 1; 0; 1; 5; 4 ] in
  equal (array Dtypes.value)
    (float_values [| 7.; 13. |])
    (List.assoc 0
       (Run.on_host prg
          [ (1, int_values x); (2, float_values (Array.init 16 Float.of_int)) ]))

(* [at[l, j] = p[l, j] & 15] and [out[l, j] = table[at[l, j]]] over 2 rows of 4,
   where [p[l, j]] is [q[l, j]] for the first three and [max_k (x[l, k] ^ 5)]
   for the last, chosen by the bits of [j], with [j] and [k] unrolled: one of
   four places, which are stored as a vector, folds the lanes of another. *)
let chosen_index_kernel () =
  let out = Shape.param ~shape:[ Int 8 ] 0 Float32
  and at = Shape.param ~shape:[ Int 8 ] 1 Int64
  and q = Shape.param ~shape:[ Int 8 ] 2 Int64
  and x = Shape.param ~shape:[ Int 16 ] 3 Int64
  and table = Shape.param ~shape:[ Int 16 ] 4 Float32 in
  let i64 n = Ops.const ~dtype:Int64 (`Int (Bigint.of_int n)) in
  let l = Ops.range ~axis_type:Weak (Int 2) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 4) [ 1 ]
  and k = Ops.range ~axis_type:Weak (Int 8) [ 2 ] in
  let cell = Ops.O.((l * int 4) + j) in
  let v = Ops.alu (Ops.index x [ Ops.O.((l * int 8) + k) ]) Op.Xor [ i64 5 ] in
  let greatest = Ops.reduce v Op.Max [ k ] in
  let given n = Ops.index q [ Ops.O.((l * int 4) + int n) ] in
  let by_bit x y = Ops.where Ops.O.(j % int 2 < int 1) x y in
  let chosen =
    Ops.where
      Ops.O.(j < int 2)
      (by_bit (given 0) (given 1))
      (by_bit (given 2) greatest)
  in
  let place = Ops.alu chosen Op.And [ i64 15 ] in
  (* The bit of [j] makes two loops of it, so that [k]'s is the last of four. *)
  let whole axis =
    Opt.Split { axis; amount = 0; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:(List.map whole [ 3; 2; 1 ]) ())
    [
      Ops.end_
        (Ops.group
           [
             Ops.store (Ops.index out [ cell ])
               (Ops.index table [ Ops.cast place Weak_int ]);
             Ops.store (Ops.index at [ cell ]) place;
           ])
        [ l; j ];
    ]

let folds_into_one_address_of_four () =
  let prg = Codegen.to_program (chosen_index_kernel ()) (Lazy.force host) in
  let apart u = Ops.op u = Op.Xor && Shape.shape_opt u = Some [] in
  equal (list op_w) []
    (List.map Ops.op (List.filter apart (Ops.src (Ops.nth prg 1))));
  let x = [ 0; 1; 2; 5; 4; 7; 1; 0; 5; 4; 8; 1; 0; 1; 5; 4 ]
  and q = [ 3; 1; 2; 0; 9; 14; 6; 0 ]
  and places = [ 3; 1; 2; 7; 9; 14; 6; 13 ] in
  let written =
    Run.on_host prg
      [
        (2, int_values q);
        (3, int_values x);
        (4, float_values (Array.init 16 Float.of_int));
      ]
  in
  let floats = Array.of_list (List.map Float.of_int places) in
  equal (array Dtypes.value) (int_values places) (List.assoc 1 written);
  equal (array Dtypes.value) (float_values floats) (List.assoc 0 written)

(* [out[l, j] = if 0 < f (first + j) - f (first + l) then 0 else x[4 l + j]]
   over 2 rows of 2, unrolled, the distance of int64s: each load's gate reads
   two lanes of the vector of [f]'s values at the places [first + j]. The
   program's uops. *)
let gated_by_distance f =
  let out = Shape.param ~shape:[ Int 4 ] 0 Float32
  and x = Shape.param ~shape:[ Int 6 ] 1 Float32 in
  let first =
    Ops.variable "first" (Dtype.Value.of_int 0) (Dtype.Value.of_int 2)
  in
  let l = Ops.range ~axis_type:Weak (Int 2) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 2) [ 1 ] in
  let at i = f (Ops.bitcast (Ops.cast Ops.O.(first + i) Int64) Uint64) in
  let distance = Ops.bitcast Ops.O.(at j - at l) Int64 in
  let kept = Ops.index x [ Ops.O.((l * int 4) + j) ] in
  let whole axis =
    Opt.Split { axis; amount = 0; target = Upcast; top = false }
  in
  let sink =
    Ops.sink
      ~kernel:(Ops.kernel_info ~opts_to_apply:(List.map whole [ 1; 0 ]) ())
      [
        Ops.end_
          (Ops.store
             (Ops.index out [ Ops.O.((l * int 2) + j) ])
             (Ops.where Ops.O.(int 0 < distance) (Ops.float 0.) kept))
          [ l; j ];
      ]
  in
  Ops.toposort ~calls:Skip (Codegen.full_rewrite_to_sink sink x86)

(* Two places differ by a constant, so the gates are constants. *)
let gates_on_places () =
  let compares u = Ops.op u = Op.Cmplt || Ops.op u = Op.Where in
  equal (list op_w) []
    (List.map Ops.op (List.filter compares (gated_by_distance Fun.id)))

(* The bits of two places don't: computed apart, each is computed again. *)
let gates_on_bits () =
  let five = Ops.const ~dtype:Uint64 (`Int (Bigint.of_int 5)) in
  let bits x = Ops.alu x Op.Xor [ five ] in
  let xors u = Ops.op u = Op.Xor in
  equal
    (list (list int))
    [ [ 2 ] ]
    (List.map Shape.max_shape (List.filter xors (gated_by_distance bits)))

(* A dot product of 2 rows of [n] float64 pairs, the rows' axis upcast whole and
   the reduce unrolled: a sum of each row's [n] lanes of products. *)
let dot_kernel n =
  let size = 2 * n in
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 2 ] 0 Float64 in
  let x = Shape.param ~shape:[ Int size ] 1 Float64 in
  let y = Shape.param ~shape:[ Int size ] 2 Float64 in
  let l = Ops.range ~axis_type:Weak (Int 2) [ 0 ] in
  let r = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
  let at p = Ops.index p [ (l * int n) + r ] in
  let sum = Ops.reduce (at x * at y) Op.Add [ r ] in
  let whole axis target = Opt.Split { axis; amount = 0; target; top = false } in
  Ops.sink
    ~kernel:
      (Ops.kernel_info ~opts_to_apply:[ whole 0 Upcast; whole 1 Upcast ] ())
    [ Ops.end_ (Ops.store (Ops.index out [ l ]) sum) [ l ] ]

(* The factors of the [k]th product of sums of groups of [n] products, each
   product needing more bits than a double holds: a group's first products are
   small and the rest come in pairs of opposite sign, so the group's sum stays
   small and keeps the bits of its last product that a product rounded alone
   loses. A sum that rounds each product apart then differs in every output,
   which each test checks as its inputs' witness. *)
let separating_factors n k =
  let t = k mod n and small = if n mod 2 = 0 then 2 else 1 in
  let scale = if t < small then 0x1p-10 else 1. in
  let sign = if t < small || (t - small) mod 2 = 0 then 1. else -1. in
  ( sign *. scale *. (1. +. Float.ldexp (Float.of_int ((2 * k) + 3)) (-30)),
    1. +. Float.ldexp (Float.of_int ((4 * k) + 7)) (-30) )

(* A product rounded alone: [Sys.opaque_identity] keeps a compiler from fusing
   it with the sum it is added to, as arm64's would. *)
let rounded_product a b = Sys.opaque_identity (a *. b)

(* Each unrolled lane's products of the two rows are one vector of the rows: the
   first lane's a product, each other's a multiply-add into the running sums, so
   each row adds its products in order, each rounded once with its sum. *)
let sums_products n () =
  let k = dot_kernel n in
  let c = in_c k and prg = for_host k in
  let uops = Ops.src (Ops.nth c 1) in
  equal
    (list (triple op_w int int))
    [ (Op.Mul, 2, 1); (Op.Mulacc, 2, n - 1) ]
    (List.filter
       (fun (o, _, _) -> Op.equal o Op.Mul || Op.equal o Op.Mulacc)
       (vector_operations uops));
  let x = Array.init (2 * n) (fun k -> fst (separating_factors n k))
  and y = Array.init (2 * n) (fun k -> snd (separating_factors n k)) in
  let row add i =
    let s = ref (x.(i * n) *. y.(i * n)) in
    for k = 1 to n - 1 do
      s := add x.((i * n) + k) y.((i * n) + k) !s
    done;
    `Float !s
  in
  let fused = Array.init 2 (row Float.fma)
  and apart = Array.init 2 (row (fun a b s -> s +. rounded_product a b)) in
  equal ~msg:"rows whose products rounded apart give the same sum" (list int) []
    (List.filter
       (fun i -> Testable.equal Dtypes.value fused.(i) apart.(i))
       [ 0; 1 ]);
  equal (array Dtypes.value) fused
    (List.assoc 0
       (Run.on_host prg [ (1, float_values x); (2, float_values y) ]))

(* [out[i, j] = sum_k x[i, k] * w[j, k]] for [i] and [j] below 8 and [k] below
   [n], both float64 operands stored along the sum, as a linear layer's input
   and its matrix stored [out; in], [i] and [j] upcast whole and [k] unrolled by
   4. *)
let transposed_kernel n =
  let out = Shape.param ~shape:[ Int 64 ] 0 Float64 in
  let x = Shape.param ~shape:[ Int (8 * n) ] 1 Float64 in
  let w = Shape.param ~shape:[ Int (8 * n) ] 2 Float64 in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int 8) [ 1 ] in
  let k = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let product =
    Ops.index x [ (i * int n) + k ] * Ops.index w [ (j * int n) + k ]
  in
  let sum = Ops.reduce product Op.Add [ k ] in
  let split axis amount target =
    Opt.Split { axis; amount; target; top = false }
  in
  Ops.sink
    ~kernel:
      (Ops.kernel_info
         ~opts_to_apply:[ split 0 0 Upcast; split 0 0 Upcast; split 2 4 Upcast ]
         ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int 8) + j ]) sum) [ i; j ] ]

(* [out[i, j] = sum_k x[i, k] * w[j, k]] for [i] below 8 and [j] below 2 and [k]
   below [n], float32, [i] and [j] upcast whole and [k] unrolled by 4: the
   expander numbers the lane axes [i] then [j], so the last is the narrower. *)
let widest_kernel n =
  let out = Shape.param ~shape:[ Int 16 ] 0 Float32 in
  let x = Shape.param ~shape:[ Int (8 * n) ] 1 Float32 in
  let w = Shape.param ~shape:[ Int (2 * n) ] 2 Float32 in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int 2) [ 1 ] in
  let k = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let product =
    Ops.index x [ (i * int n) + k ] * Ops.index w [ (j * int n) + k ]
  in
  let sum = Ops.reduce product Op.Add [ k ] in
  let split axis amount target =
    Opt.Split { axis; amount; target; top = false }
  in
  Ops.sink
    ~kernel:
      (Ops.kernel_info
         ~opts_to_apply:[ split 0 0 Upcast; split 0 0 Upcast; split 2 4 Upcast ]
         ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int 2) + j ]) sum) [ i; j ] ]

(* The sum runs along its widest lane axis, [i]'s 8, not its last, [j]'s 2:
   every multiply-add is a vector of 8 lanes, and every output adds its products
   in order, exact on small integers. *)
let runs_widest () =
  let n = 16 in
  let k = widest_kernel n in
  let c = in_c k and prg = for_host k in
  let uops = Ops.src (Ops.nth c 1) in
  equal (list int) ~msg:"lanes of the multiply-adds" [ 8 ]
    (List.sort_uniq compare
       (List.filter_map
          (fun (o, lanes, _) ->
            if Op.equal o Op.Mulacc then Some lanes else None)
          (vector_operations uops)));
  let x = Array.init (8 * n) (fun k -> Float.of_int ((k mod 7) - 3))
  and w = Array.init (2 * n) (fun k -> Float.of_int ((k mod 5) - 2)) in
  let out e =
    let i = e / 2 and j = e mod 2 in
    let s = ref 0. in
    for k = 0 to n - 1 do
      s := !s +. (x.((i * n) + k) *. w.((j * n) + k))
    done;
    `Float !s
  in
  equal (array Dtypes.value) (Array.init 16 out)
    (List.assoc 0
       (Run.on_host prg [ (1, float_values x); (2, float_values w) ]))

(* [out[i, j] = sum_k float32 a[i, k] * float32 b[k, j]] for [i] below 4, [j]
   below 16 and [k] below [n], [a] and [b] bfloat16, [i] and [j] upcast whole
   and [k] unrolled by 4: a step reads 4 rows of [b], each of 16 lanes, that
   every row of [a] multiplies. *)
let converted_kernel n =
  let out = Shape.param ~shape:[ Int 64 ] 0 Float32 in
  let a = Shape.param ~shape:[ Int (4 * n) ] 1 Bfloat16 in
  let b = Shape.param ~shape:[ Int (16 * n) ] 2 Bfloat16 in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int 16) [ 1 ] in
  let k = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let wide x = Ops.cast x Float32 in
  let product =
    wide (Ops.index a [ (i * int n) + k ])
    * wide (Ops.index b [ (k * int 16) + j ])
  in
  let sum = Ops.reduce product Op.Add [ k ] in
  let split axis amount target =
    Opt.Split { axis; amount; target; top = false }
  in
  Ops.sink
    ~kernel:
      (Ops.kernel_info
         ~opts_to_apply:[ split 0 0 Upcast; split 0 0 Upcast; split 2 4 Upcast ]
         ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int 16) + j ]) sum) [ i; j ] ]

(* The sum runs along [j], and [b]'s conversion, which every row reads, computes
   each run's 16 lanes as one vector in the order of its loads, [b] being stored
   along [j]: no operation computes more lanes than a run. Converted whole, it
   would hold the 64 lanes of a step in the order of [j] then [k] and take each
   run apart. *)
let converts_runs () =
  let n = 16 in
  let k = converted_kernel n in
  let c = in_c k and prg = for_host k in
  let uops = Ops.src (Ops.nth c 1) in
  equal (list int) ~msg:"lanes of the operations on vectors" [ 16 ]
    (List.sort_uniq compare
       (List.map (fun (_, lanes, _) -> lanes) (vector_operations uops)));
  let a = small_integers 3 (4 * n) and b = small_integers 4 (16 * n) in
  let exact e =
    let i = e / 16 and j = e mod 16 in
    let s = ref 0 in
    for q = 0 to n - 1 do
      s := !s + (a.((i * n) + q) * b.((q * 16) + j))
    done;
    `Float (Float.of_int !s)
  in
  let values x = Array.map (fun v -> `Float (Float.of_int v)) x in
  equal (array Dtypes.value) (Array.init 64 exact)
    (List.assoc 0 (Run.on_host prg [ (1, values a); (2, values b) ]))

(* [out[i, j] = sum_k a[i, k] * bitcast_f32 b[k, j]] for [i] and [j] below 4 and
   [k] below 12, [a] float32 and [b] uint32, [i] and [j] upcast whole and [k]
   unrolled by 3: a run of 4 lanes reads a bitcast of 12 lanes that every row
   shares. *)
let bitcast_kernel () =
  let out = Shape.param ~shape:[ Int 16 ] 0 Float32 in
  let a = Shape.param ~shape:[ Int 48 ] 1 Float32 in
  let b = Shape.param ~shape:[ Int 48 ] 2 Uint32 in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
  let k = Ops.range ~axis_type:Weak (Int 12) [ 2 ] in
  let product =
    Ops.index a [ (i * int 12) + k ]
    * Ops.bitcast (Ops.index b [ (k * int 4) + j ]) Float32
  in
  let sum = Ops.reduce product Op.Add [ k ] in
  let split axis amount target =
    Opt.Split { axis; amount; target; top = false }
  in
  Ops.sink
    ~kernel:
      (Ops.kernel_info
         ~opts_to_apply:[ split 0 0 Upcast; split 0 0 Upcast; split 2 3 Upcast ]
         ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int 4) + j ]) sum) [ i; j ] ]

(* The bitcast that the rows share keeps its lanes on vectors, and so do the
   products: no bitcast, product or multiply-add of float32 is computed lane by
   lane, and every output adds its products exactly. *)
let bitcasts_shared () =
  let prg = Codegen.to_program (bitcast_kernel ()) (Lazy.force host) in
  let apart u =
    List.mem (Ops.op u) Op.[ Bitcast; Mul; Mulacc ]
    && Shape.shape_opt u = Some []
    && Dtype.equal (Ops.dtype u) Float32
  in
  equal (list op_w) ~msg:"float32 operations computed lane by lane" []
    (List.map Ops.op (List.filter apart (Ops.src (Ops.nth prg 1))));
  let a = small_integers 5 48 and b = small_integers 6 48 in
  let exact e =
    let i = e / 4 and j = e mod 4 in
    let s = ref 0 in
    for q = 0 to 11 do
      s := !s + (a.((i * 12) + q) * b.((q * 4) + j))
    done;
    `Float (Float.of_int !s)
  in
  let floats = Array.map (fun v -> `Float (Float.of_int v)) a in
  let bits =
    Array.map
      (fun v ->
        let w = Int32.bits_of_float (Float.of_int v) in
        `Int (Bigint.of_int (Int32.to_int w land 0xFFFF_FFFF)))
      b
  in
  equal (array Dtypes.value) (Array.init 16 exact)
    (List.assoc 0 (Run.on_host prg [ (1, floats); (2, bits) ]))

(* [out[i, j] = sum_k a[i, k] * float32 (k + j)] for [i] and [j] below 4 and [k]
   below 12, [i] and [j] upcast whole and [k] unrolled by 3: the product reads
   its ranges' values, whose unrolled lanes are a stack of indices, no
   elementwise operation, under the run's views. *)
let arange_kernel () =
  let out = Shape.param ~shape:[ Int 16 ] 0 Float32 in
  let a = Shape.param ~shape:[ Int 48 ] 1 Float32 in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
  let k = Ops.range ~axis_type:Weak (Int 12) [ 2 ] in
  let product = Ops.index a [ (i * int 12) + k ] * Ops.cast (k + j) Float32 in
  let sum = Ops.reduce product Op.Add [ k ] in
  let split axis amount target =
    Opt.Split { axis; amount; target; top = false }
  in
  Ops.sink
    ~kernel:
      (Ops.kernel_info
         ~opts_to_apply:[ split 0 0 Upcast; split 0 0 Upcast; split 2 3 Upcast ]
         ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int 4) + j ]) sum) [ i; j ] ]

(* A run whose views show a stack of lanes reads the stack's lanes: every output
   adds its products exactly. *)
let arange_runs () =
  let prg = Codegen.to_program (arange_kernel ()) (Lazy.force host) in
  let a = small_integers 7 48 in
  let exact e =
    let i = e / 4 and j = e mod 4 in
    let s = ref 0 in
    for k = 0 to 11 do
      s := !s + (a.((i * 12) + k) * (k + j))
    done;
    `Float (Float.of_int !s)
  in
  let floats = Array.map (fun v -> `Float (Float.of_int v)) a in
  equal (array Dtypes.value) (Array.init 16 exact)
    (List.assoc 0 (Run.on_host prg [ (1, floats) ]))

(* [out[k, i] = w[i, k]] for the [n] rows of [w], of [dt], and the first
   [columns] of their 32 columns, both upcast whole. *)
let flipped_kernel dt n columns =
  let w = Shape.param ~shape:[ Int (32 * n) ] 1 dt in
  let out = Shape.param ~shape:[ Int (columns * n) ] 0 dt in
  let open Ops.O in
  let k = Ops.range ~axis_type:Weak (Int columns) [ 0 ] in
  let i = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
  let value = Ops.index w [ (i * int 32) + k ] in
  let whole =
    Opt.Split { axis = 0; amount = 0; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ whole; whole ] ())
    [ Ops.end_ (Ops.store (Ops.index out [ (k * int n) + i ]) value) [ k; i ] ]

(* One vector holds several columns: each shuffle still takes lanes of at most
   two vectors, though a row holds more lanes than there are rows. *)
let flips dt n columns =
  let kernel = flipped_kernel dt n columns in
  let prg = Codegen.to_program kernel (Lazy.force host) in
  let uops = Ops.src (Ops.nth prg 1) in
  equal int ~msg:"stacks of lanes of more than two vectors, out of their order"
    0
    (List.length (List.filter Uops.gathered uops));
  let value e =
    if Dtype.is_bool dt then `Int (Bigint.of_int (Bool.to_int (e mod 3 = 0)))
    else Dtype.truncate dt (`Int (Bigint.of_int e))
  in
  equal (array Dtypes.value)
    (Array.init (columns * n) (fun e -> value ((e mod n * 32) + (e / n))))
    (List.assoc 0 (Run.on_host prg [ (1, Array.init (32 * n) value) ]))

(* Each step's vectors of [w] along [j] are the columns of the 8 rows of 4 lanes
   it loads along the sum: they are computed by a transpose, in pieces of 2
   doubles, whose every vector takes lanes of at most two others, one shuffle
   each, and every output adds its products in order, each rounded once with its
   sum. A vector that is other vectors' lanes in order, as the loads of a piece
   of 16 bytes each that make arm64's 8 lanes, takes no shuffle. *)
let transposes n () =
  let prg = Codegen.to_program (transposed_kernel n) (Lazy.force host) in
  let uops = Ops.src (Ops.nth prg 1) in
  equal int ~msg:"stacks of lanes of more than two vectors, out of their order"
    0
    (List.length (List.filter Uops.gathered uops));
  let x = Array.init (8 * n) (fun k -> fst (separating_factors 4 k))
  and w = Array.init (8 * n) (fun k -> snd (separating_factors 4 k)) in
  (* each step of 4 is a product and 3 multiply-adds, added to the sum *)
  let out add e =
    let i = e / 8 and j = e mod 8 in
    let step b =
      let p t = (x.((i * n) + (4 * b) + t), w.((j * n) + (4 * b) + t)) in
      let a0, b0 = p 0 in
      List.fold_left
        (fun c t ->
          let a, b = p t in
          add a b c)
        (a0 *. b0) [ 1; 2; 3 ]
    in
    let s = ref 0. in
    for b = 0 to (n / 4) - 1 do
      s := !s +. step b
    done;
    `Float !s
  in
  let fused = Array.init 64 (out Float.fma)
  and apart = Array.init 64 (out (fun a b c -> c +. rounded_product a b)) in
  equal ~msg:"outputs whose products rounded apart give the same sum" (list int)
    []
    (List.filter
       (fun e -> Testable.equal Dtypes.value fused.(e) apart.(e))
       (List.init 64 Fun.id));
  equal (array Dtypes.value) fused
    (List.assoc 0
       (Run.on_host prg [ (1, float_values x); (2, float_values w) ]))

(* Kernels of 8 int32s whose vectors fold to a constant, 0 or 1, once they are
   decomposed. *)
let folded_vectors =
  let param slot dt = Shape.param ~shape:[ Int 8 ] slot dt in
  let stored opts_to_apply place x =
    Ops.sink
      ~kernel:(Ops.kernel_info ~opts_to_apply ())
      [ place (Ops.store (Ops.index (param 0 Int32) [ fst x ]) (snd x)) ]
  in
  [
    (* The greater of two is not below the greater of it and one of them. *)
    ( "stored whole",
      (fun () ->
        let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
        let at slot = Ops.index (param slot Int32) [ i ] in
        let greater a b = Ops.alu a Max [ b ] in
        let m = greater (at 1) (at 2) in
        let below = Ops.lt m (greater m (at 2)) in
        let lanes =
          Opt.Split { axis = 0; amount = 4; target = Upcast; top = false }
        in
        stored [ lanes ]
          (fun store -> Ops.end_ store [ i ])
          (i, Ops.cast below Int32)),
      fun _ -> 0 );
    ( "read at a lane",
      (fun () ->
        let i32 n = Ops.int ~dtype:Int32 n in
        let run = Ops.v Shrink ~src:[ param 1 Int32; i32 0; i32 8 ] in
        let x = Ops.load run [] in
        let negative = Ops.lt x (Shape.stack (List.init 8 (fun _ -> i32 0))) in
        let holds = Ops.alu (Ops.eq negative negative) Or [ negative ] in
        let lane = Ops.index holds [ i32 6 ] in
        stored [] Fun.id (i32 0, Ops.cast lane Int32)),
      fun k -> if k = 0 then 1 else 7 );
  ]

let folds_vectors (_, kernel, want) =
  let prg = Codegen.to_program (kernel ()) (Lazy.force host) in
  let ints f = Array.init 8 (fun k -> `Int (Bigint.of_int (f k))) in
  equal (array Dtypes.value) (ints want)
    (List.assoc 0
       (Run.on_host prg
          [ (0, ints (fun _ -> 7)); (1, ints Fun.id); (2, ints (Int.sub 4)) ]))

(* The kernel that stores into slot 0, of [dt], element [i] of slot 3 where
   element [i] of slot 1 is below that of slot 2, both of [cmp], and of slot 4
   elsewhere, over [n] elements upcast whole, by their largest power of two
   first, at most 16: a selection of [n] lanes of [dt] by a comparison of [n]
   lanes of [cmp]. *)
let compare_select cmp dt n =
  let upcast amount =
    Opt.Split { axis = 0; amount; target = Upcast; top = false }
  in
  let w = min 16 (n land -n) in
  let opts = if w = n || w = 1 then [ upcast 0 ] else [ upcast w; upcast 0 ] in
  let open Ops.O in
  let param slot dt = Shape.param ~shape:[ Int n ] slot dt in
  let out = param 0 dt and a = param 1 cmp and b = param 2 cmp in
  let c = param 3 dt and d = param 4 dt in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let at p = Ops.index p [ i ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [
      Ops.end_
        (Ops.store (at out) (Ops.where (at a < at b) (at c) (at d)))
        [ i ];
    ]

(* Each lane compares the bounds of [cmp], their neighbours and 0, and selects
   between the bounds of [dt] and lanes counted from them. *)
let selects_by_comparison (cmp, dt, n) =
  let big = function `Int i -> i | _ -> invalid_arg "an integer bound" in
  let lo = big (Dtype.min cmp) and hi = big (Dtype.max cmp) in
  let edges =
    [|
      lo;
      Bigint.add lo Bigint.one;
      Bigint.minus_one;
      Bigint.zero;
      Bigint.one;
      Bigint.sub hi Bigint.one;
      hi;
    |]
  in
  let edges =
    Array.of_list (List.filter (fun e -> Bigint.leq lo e) (Array.to_list edges))
  in
  let m = Array.length edges in
  let a = Array.init n (fun k -> edges.(k mod m))
  and b = Array.init n (fun k -> edges.(k * 3 / 2 mod m)) in
  let vlo = big (Dtype.min dt) and vhi = big (Dtype.max dt) in
  let c = Array.init n (fun k -> Bigint.add vlo (Bigint.of_int k))
  and d = Array.init n (fun k -> Bigint.sub vhi (Bigint.of_int k)) in
  let ints = Array.map (fun i -> `Int i) in
  let expected =
    Array.init n (fun k -> if Bigint.lt a.(k) b.(k) then c.(k) else d.(k))
  in
  let prg = Codegen.to_program (compare_select cmp dt n) (Lazy.force host) in
  equal (array Dtypes.value) (ints expected)
    (List.assoc 0
       (Run.on_host prg [ (1, ints a); (2, ints b); (3, ints c); (4, ints d) ]))

let comparisons cmps dts lanes =
  List.concat_map
    (fun cmp ->
      List.concat_map (fun dt -> List.map (fun n -> (cmp, dt, n)) lanes) dts)
    cmps

let signed_widths = Dtype.[ Int8; Int16; Int32; Int64 ]
let unsigned_widths = Dtype.[ Uint8; Uint16; Uint32; Uint64 ]

(* A fold of an int8 [2; 2] to [2; 1], kernel [1; 2], dilation [1; 2] and
   padding [(0, 0); (1, 1)], every window in the padding. In devectorize, the
   gated load of each upcast lane folds to its own 0, so the select around it is
   a select per lane. *)
let vector_select_kernel () =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 2 ] 0 Int8 in
  let x = Shape.param ~shape:[ Int 4 ] 1 Int8 in
  let l = Ops.range ~axis_type:Weak (Int 2) [ 2 ] in
  let r0 = Ops.range ~axis_type:Weak (Int 2) [ 0 ] in
  let r1 = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
  let j = (r1 * int 3) + int 1 in
  let gate =
    ((r0 * int 2) + l < int 3)
    land (r1 < int 3)
    land ((r0 < int 1) land (j % int 5 < int 1))
  in
  let read =
    Ops.index x [ Shape.valid ((j // int 5 * int 2) + l) (r1 < int 3) ]
  in
  let value = Ops.where gate read (Ops.int ~dtype:Int8 0) in
  let sum = Ops.reduce (Ops.cast value Uint32) Op.Add [ r0; r1 ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ l ]) (Ops.cast sum Int8)) [ l ] ]

(* An unfold of a float16 whose windows all read padding, as rune lowered it
   before it lowered such an unfold to zeros: a weak 0. stored into each
   element. Upcast whole, the store is one store of four lanes, and the weak
   lowering casts the float32 stack of the constant's lanes to half: a
   conversion of a vector, which the host converts. *)
let half_zeros_kernel () =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 4 ] 0 Float16 in
  let r0 = Ops.range ~axis_type:Weak (Int 2) [ 0 ] in
  let r1 = Ops.range ~axis_type:Weak (Int 2) [ 1 ] in
  let store = Ops.store (Ops.index out [ (r0 * int 2) + r1 ]) (float 0.) in
  let whole =
    Opt.Split { axis = 0; amount = 0; target = Upcast; top = false }
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ whole ] ())
    [ Ops.end_ store [ r0; r1 ] ]

(* An elementwise kernel of many lanes on the host: a selection of [b - a] where
   [a] is below [b] and of [a * c] elsewhere, over [planes * rows * cols]
   elements of [dt], [c] a factor of each plane's column, which keeps the axes
   apart, every axis upcast whole (an upcast takes at most 16): operations of up
   to 512 lanes, the most an iteration on the host computes. Where [gathered],
   [b] is read at indices loaded from slot 4, as a gather reads; where [to_] is
   another type, the result is converted to it. *)
type wide = {
  dt : Dtype.t;
  to_ : Dtype.t;
  gathered : bool;
  planes : int;
  rows : int;
  cols : int;
}

let pp_wide ppf w =
  Format.fprintf ppf "%a to %a, %d by %d by %d%s" Dtype.pp w.dt Dtype.pp w.to_
    w.planes w.rows w.cols
    (if w.gathered then ", b gathered" else "")

let wide_lanes w = w.planes * w.rows * w.cols

let wide_kernel w =
  let n = wide_lanes w in
  (* The axes of one element fold away. An upcast moves its axis past the
     others, so the axes are upcast last first. *)
  let axes = List.filter (fun size -> size > 1) [ w.planes; w.rows; w.cols ] in
  let opts =
    List.rev
      (List.mapi
         (fun k _ ->
           Opt.Split { axis = k; amount = 0; target = Upcast; top = false })
         axes)
  in
  let columns = w.planes * w.cols in
  let open Ops.O in
  let param slot dt = Shape.param ~shape:[ Int n ] slot dt in
  let out = param 0 w.to_ and a = param 1 w.dt and b = param 2 w.dt in
  let c = Shape.param ~shape:[ Int columns ] 3 w.dt in
  let p = Ops.range ~axis_type:Weak (Int w.planes) [ 0 ]
  and i = Ops.range ~axis_type:Weak (Int w.rows) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Int w.cols) [ 2 ] in
  let e = (((p * int w.rows) + i) * int w.cols) + j in
  let at_a = Ops.index a [ e ]
  and at_c = Ops.index c [ (p * int w.cols) + j ] in
  let at_b =
    if not w.gathered then Ops.index b [ e ]
    else Ops.index b [ Ops.cast (Ops.index (param 4 Int32) [ e ]) Weak_int ]
  in
  let value = Ops.where (at_a < at_b) (at_b - at_a) (at_a * at_c) in
  let value = if Dtype.equal w.to_ w.dt then value else Ops.cast value w.to_ in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ (Ops.store (Ops.index out [ e ]) value) [ p; i; j ] ]

let floats_and_integers =
  Dtype.
    [
      Float32; Float64; Int8; Int16; Int32; Int64; Uint8; Uint16; Uint32; Uint64;
    ]

(* The types [dt]'s values convert to: a negative float has no value of an
   unsigned type. *)
let converts_to dt =
  if Dtype.is_float dt then
    List.filter (fun t -> not (Dtype.is_unsigned t)) floats_and_integers
  else floats_and_integers

(* The kernels of [shapes], each a [(planes, rows, cols)], of any type,
   conversion and gather. *)
let wide_gen shapes =
  let open Gen in
  let shape =
    of_list
      ~pp:(fun ppf (p, r, c) -> Format.fprintf ppf "%d by %d by %d" p r c)
      shapes
  in
  let* dt = of_list ~pp:Dtype.pp floats_and_integers in
  let+ to_ = of_list ~pp:Dtype.pp (converts_to dt)
  and+ gathered = bool
  and+ planes, rows, cols = shape in
  { dt; to_; gathered; planes; rows; cols }

(* The elements [seed] draws for slot [slot] of [n] of [dt]: small values, not
   negative where [dt] is unsigned, whose products fit it. *)
let wide_values dt n seed =
  let st = Random.State.make [| seed |] in
  Array.init n (fun _ ->
      let v = Random.State.int st 7 - if Dtype.is_unsigned dt then 0 else 3 in
      if Dtype.is_float dt then `Float (Float.of_int v)
      else `Int (Bigint.of_int v))

let wide_case dt to_ gathered (planes, rows, cols) =
  { dt; to_; gathered; planes; rows; cols }

(* Each clause of the host's vector lanes ({!Renderer.t.vector_lanes}): its
   draws, 20 in all, its shapes, and two examples, one converting a gathered
   operand and one converting nothing in place, which a few draws would miss. *)
let wide_classes =
  Dtype.
    [
      ( "an operation of at most 64 lanes computes one vector and writes what \
         its kernel writes",
        6,
        [ (1, 1, 2); (1, 1, 16); (1, 3, 11); (1, 3, 16); (1, 4, 16) ],
        [
          wide_case Float32 Int32 true (1, 2, 16);
          wide_case Int16 Int16 false (1, 3, 16);
        ] );
      ( "an operation of a multiple of 64 lanes computes vectors of 64 and \
         writes what its kernel writes",
        3,
        [ (1, 8, 16); (1, 12, 16) ],
        [
          wide_case Int32 Int8 true (2, 16, 16);
          wide_case Uint16 Uint16 false (1, 8, 16);
        ] );
      ( "an operation of 64k + 1 lanes computes its last 65 as vectors of 33 \
         and 32 and writes what its kernel writes",
        6,
        [ (1, 5, 13); (1, 13, 5) ],
        [
          wide_case Int16 Float64 true (1, 5, 13);
          wide_case Uint8 Uint8 false (1, 13, 5);
        ] );
      ( "an operation of other lanes computes vectors of 64 and one of the \
         rest and writes what its kernel writes",
        5,
        [
          (1, 5, 16);
          (1, 9, 9);
          (1, 7, 14);
          (1, 13, 10);
          (1, 11, 12);
          (2, 13, 16);
          (2, 16, 9);
          (2, 11, 13);
        ],
        [
          wide_case Float64 Float32 true (1, 5, 16);
          wide_case Float32 Float32 false (1, 7, 14);
        ] );
    ]

(* On the host, an operation of any lanes, a conversion among them, computes
   vectors of at most 64 of them ([host_vectors]), none apart, and the program
   writes what its kernel writes, node by node. *)
let computes_wide w =
  let n = wide_lanes w in
  cover "a conversion" (not (Dtype.equal w.dt w.to_));
  cover "no conversion" (Dtype.equal w.dt w.to_);
  cover "a gathered operand" w.gathered;
  cover "operands read in place" (not w.gathered);
  let k = wide_kernel w in
  let c = in_c k and prg = for_host k in
  let widths = List.map fst (host_vectors n) in
  let ops = vector_operations (Ops.src (Ops.nth c 1)) in
  equal
    (list (triple op_w int int))
    []
    (List.filter (fun (_, l, _) -> not (List.mem l widths)) ops);
  (* The selection's vectors hold all its lanes, none computed apart: each of
     its operations computes [n] lanes, or a multiple of [n] where a conversion
     computes it too, as an int64's conversion to a float32 compares its
     words. *)
  let lanes o =
    List.fold_left
      (fun t (o', l, c) -> if Op.equal o o' then t + (l * c) else t)
      0 ops
  in
  equal
    (list (pair op_w int))
    []
    (List.filter
       (fun (_, l) -> l = 0 || l mod n <> 0)
       (List.map (fun o -> (o, lanes o)) Op.[ Cmplt; Sub; Where ]));
  equal (list int) []
    (List.filter (fun l -> l > host_lanes) (vector_types (source c)));
  let gathered =
    if not w.gathered then []
    else
      let st = Random.State.make [| 4 |] in
      [ (4, int_values (List.init n (fun _ -> Random.State.int st n))) ]
  in
  let buffers =
    [
      (1, wide_values w.dt n 1);
      (2, wide_values w.dt n 2);
      (3, wide_values w.dt (w.planes * w.cols) 3);
    ]
    @ gathered
  in
  let expected = Array.make n (`Int Bigint.zero) in
  List.iter
    (fun (slot, e, v) -> if slot = 0 then expected.(e) <- v)
    (Interpreter.writes ~buffers k);
  equal (array Dtypes.value) expected (List.assoc 0 (Run.on_host prg buffers))

let vectors =
  group "vectors in programs"
    [
      (* every window reads padding: [(3 r1 + 1) % 5 = 0] holds at [r1 = 3]
         alone, which [r1 < 3] excludes, so each sum is 0 *)
      test "a select of lanes whose loads all fold computes their zeros"
        (fun () ->
          let prg =
            Setting.context
              [ B (Setting.spec, 1) ]
              (fun () ->
                Codegen.to_program (vector_select_kernel ()) (Lazy.force host))
          in
          equal (array Dtypes.value)
            (int_values [ 0; 0 ])
            (List.assoc 0 (Run.on_host prg [ (1, int_values [ 1; 2; 3; 4 ]) ])));
      test
        "a weak constant stored into four lanes of half on the host converts \
         them" (fun () ->
          let prg =
            Codegen.to_program (half_zeros_kernel ()) (Lazy.force host)
          in
          equal (array Dtypes.value)
            (Array.make 4 (`Float 0.))
            (List.assoc 0 (Run.on_host prg [])));
      group "no program applies an elementwise operation to a vector"
        (per_row
           ~only:(fun row -> compiles row && not (computes_on_vectors row))
           applies_no_elementwise_operation_to_a_vector);
      group "a host program computes on vectors of its lanes"
        (per_row
           ~only:(fun row -> compiles row && computes_on_vectors row)
           applies_operations_to_vectors_of_lanes);
      test "a host sum of 2 rows of 3 lanes computes a vector of 6 and one of 3"
        (fun () ->
          let k = six_lanes_kernel () in
          let c = in_c k and prg = for_host k in
          equal
            (slist (triple op_w int int) compare)
            [ (Op.Shr, 6, 1); (Op.Cast, 3, 3); (Op.Add, 3, 1) ]
            (vector_operations (Ops.src (Ops.nth c 1)));
          let bytes = Array.map (fun b -> `Int (Bigint.of_int b)) in
          equal (array Dtypes.value)
            (bytes [| 0x1 + 0x2; 0xf + 0x0; 0x7 + 0x8 |])
            (List.assoc 0
               (Run.on_host prg
                  [ (1, bytes [| 0x10; 0x2f; 0xf3; 0x04; 0x7a; 0x80 |]) ])));
      test "a host program of 48 lanes computes one vector" (selects_rows 3 16);
      test "a host program of 24 lanes computes one vector" (selects_rows 3 8);
      test "a host program of 128 lanes computes vectors of 64"
        (selects_rows 8 16);
      test "a host program of 80 lanes computes vectors of 64 and 16"
        (selects_rows 5 16);
      test "a host program of 65 lanes computes vectors of 33 and 32"
        (selects_rows 5 13);
      cases
        "a host selection by a broadcast of computed lanes computes no lane \
         apart"
        ~id:(fun (rows, cols) -> Printf.sprintf "%d by %d lanes" rows cols)
        [ (12, 3); (4, 3) ]
        (fun (rows, cols) -> holds_lanes rows cols ());
      test "an address that folds a host vector's lanes computes none apart"
        folds_into_an_address;
      test "nor does one of four places that are chosen and stored"
        folds_into_one_address_of_four;
      test "a gate on the distance of two unrolled places is computed ahead"
        gates_on_places;
      test "a gate on the distance of two places' bits computes none apart"
        gates_on_bits;
      cases "a host selection by stored masks computes no lane apart"
        ~id:(fun (rows, cols) -> Printf.sprintf "%d by %d lanes" rows cols)
        [ (2, 3); (2, 8); (4, 16) ]
        selects_by_masks;
      cases "a host program of n lanes computes one vector"
        ~id:(Printf.sprintf "%d lanes") [ 3; 5; 7; 9; 12; 15; 16 ] (fun n ->
          selects_lanes n ());
      group "host operations of any lanes"
        (List.map
           (fun (name, count, shapes, examples) ->
             prop ~count ~examples name
               (Gen.with_pp pp_wide (wide_gen shapes))
               computes_wide)
           wide_classes);
      cases
        "a host sum of a product's unrolled lanes multiplies vectors of its \
         output lanes" ~id:(Printf.sprintf "%d lanes") [ 3; 4; 9 ] (fun n ->
          sums_products n ());
      test
        "a host sum whose last lane axis holds one lane multiplies vectors of \
         the axis before it" (fun () ->
          (* ffn_clang's sums hold runs of 16 lanes and a last axis of one: each
             multiply-add is a vector of the 16 *)
          let row = List.find (fun row -> row "name" = "ffn_clang") rows in
          let scalar u = Ops.op u = Op.Mulacc && Shape.shape_opt u = Some [] in
          equal int ~msg:"multiply-adds of one lane" 0
            (List.length
               (List.filter scalar (Ops.src (Ops.nth (program row) 1)))));
      test
        "a host sum whose widest lane axis is not its last multiplies vectors \
         of the widest"
        runs_widest;
      test
        "a host sum of products converts a conversion its rows share one run \
         at a time"
        converts_runs;
      test
        "a host sum of products keeps a bitcast its rows share on vectors in \
         runs narrower than a register"
        bitcasts_shared;
      test
        "a host sum of products reads a run of its range's values through \
         views of their lanes"
        arange_runs;
      cases
        "a host product of operands stored along its sum gathers its vectors \
         by a transpose of two-vector shuffles" ~id:(Printf.sprintf "sum of %d")
        [ 16; 40 ] (fun n -> transposes n ());
      cases
        "a host vector of several columns is gathered by a transpose of \
         two-vector shuffles"
        ~id:(fun (dt, n, columns) ->
          Format.asprintf "%d rows of %d %a" n columns Dtype.pp dt)
        Dtype.
          [
            (Float32, 4, 4);
            (Float32, 8, 4);
            (Float32, 16, 4);
            (Int16, 4, 8);
            (Uint8, 4, 8);
            (Uint8, 4, 16);
            (Uint8, 8, 16);
            (Bool, 4, 16);
          ]
        (fun (dt, n, columns) -> flips dt n columns);
      cases "a host vector that folds to a constant is"
        ~id:(fun (name, _, _) -> name)
        folded_vectors folds_vectors;
      group "a host selection by a comparison of integers takes each lane's arm"
        (List.map
           (fun (name, cmps, dts, lanes) ->
             let rows = comparisons cmps dts lanes in
             cases name
               ~id:(fun (cmp, dt, n) ->
                 Format.asprintf "%a by %a, %d lanes" Dtype.pp dt Dtype.pp cmp n)
               rows
               (compiled_table
                  (fun (cmp, dt, n) -> [ compare_select cmp dt n ])
                  rows selects_by_comparison))
           [
             ("of 8 lanes", integer_types, integer_types, [ 8 ]);
             ("of 16 lanes", integer_types, integer_types, [ 16 ]);
             ("of 32 lanes", integer_types, integer_types, [ 32 ]);
             ( "of 3, 6, 12, 24 or 48 lanes",
               signed_widths,
               unsigned_widths,
               [ 3; 6; 12; 24; 48 ] );
           ]);
    ]

(* Signed zeros *)

(* [padded ~flip fill before after xs] stores into a new buffer the float32
   values [xs] padded with [before] and [after] elements of [fill], as a pad by
   a value other than +0. is lowered: [fill] is selected off a mask of [xs]'
   elements, the pad's own zeros only where the mask holds. With [flip], the
   selection is by the mask's negation, [fill] first. *)
let padded ?(flip = false) fill before after xs =
  let n = Array.length xs in
  let x = Ops.new_buffer ~slot:1 "CPU" n Float32 in
  let padding = [ Some (Ops.Int before, Ops.Int after) ] in
  let mask = Shape.pad (Shape.const_like ~dtype:Bool x (`Bool true)) padding in
  let fill = Ops.float ~dtype:Float32 fill in
  let value =
    if flip then Ops.where (Ops.logical_not mask) fill (Shape.pad x padding)
    else Ops.where mask (Shape.pad x padding) fill
  in
  let out = Ops.new_buffer ~slot:0 "CPU" (n + before + after) Float32 in
  (Ops.sink [ Ops.after out [ Ops.store out value ] ], value)

(* [scheduled sink] is the one kernel of [sink]'s schedule, with the slot of the
   buffer each of its parameters stands for. *)
let scheduled sink =
  let slot a =
    match Ops.arg a with
    | Param { slot; _ } -> slot
    | _ -> invalid_arg "an argument that is not storage"
  in
  match
    Ops.src (fst (Realized.create_linear_with_vars ~cores:Cores.host sink))
  with
  | [ call ] -> (Ops.body call, List.map slot (Ops.src_without_body call))
  | calls -> Format.kasprintf invalid_arg "%d kernels" (List.length calls)

(* [output slots values] is the contents of buffer 0 among the contents [values]
   of a kernel's parameters, and [input slots xs] binds buffer 1's parameter to
   [xs]. *)
let parameter slots b = Option.get (List.find_index (Int.equal b) slots)
let input slots xs = [ (parameter slots 1, float_values xs) ]

let padding_computed ?flip fill before after xs =
  let sink, value = padded ?flip fill before after xs in
  let kernel, slots = scheduled sink in
  let lowered =
    Codegen.full_rewrite_to_sink ~optimize:false kernel
      (Lazy.force host_uncompiled)
  in
  let out = parameter slots 0 in
  let written =
    List.filter_map
      (fun (s, _, v) -> if s = out then Some v else None)
      (Interpreter.writes ~buffers:(input slots xs) lowered)
  in
  let expected =
    Array.to_list
      (Array.map
         (function #Dtype.value as v -> v | `Invalid -> invalid_arg "Invalid")
         (Tensors.eval ~buffers:[ (1, float_values xs) ] value))
  in
  equal (list Dtypes.value) expected written

let zeros = Gen.of_list ~pp:Format.pp_print_float [ 0.; -0. ]

let signed_zero_pads =
  Gen.map
    (fun ((flip, fill), (before, (after, xs))) ->
      (flip, fill, before, after, Array.of_list xs))
    (Gen.pair (Gen.pair Gen.bool zeros)
       (Gen.pair (Gen.int_range 0 3)
          (Gen.pair (Gen.int_range 0 3)
             (Gen.list ~size:(Gen.int_range 1 4)
                (Gen.of_list ~pp:Format.pp_print_float
                   [ 0.; -0.; 1.; -2.5; Float.nan ])))))

let signed_zeros =
  group "signed zeros"
    [
      test "a pad with -0. fill computes -0." (fun () ->
          let sink, _ = padded (-0.) 1 1 [| 1.; 2. |] in
          let kernel, slots = scheduled sink in
          let prg = Codegen.to_program kernel (Lazy.force host) in
          let results = Run.on_host prg (input slots [| 1.; 2. |]) in
          equal (array Dtypes.value)
            (float_values [| -0.; 1.; 2.; -0. |])
            (List.assoc (parameter slots 0) results));
      test "Shape.pad by -0. computes -0. on the padding" (fun () ->
          let x = Ops.new_buffer ~slot:1 "CPU" 2 Float32 in
          let value =
            Shape.pad ~value:(`Float (-0.)) x [ Some (Ops.Int 1, Ops.Int 1) ]
          in
          let out = Ops.new_buffer ~slot:0 "CPU" 4 Float32 in
          let kernel, slots =
            scheduled (Ops.sink [ Ops.after out [ Ops.store out value ] ])
          in
          let prg = Codegen.to_program kernel (Lazy.force host) in
          let results = Run.on_host prg (input slots [| 1.; 2. |]) in
          equal (array Dtypes.value)
            (float_values [| -0.; 1.; 2.; -0. |])
            (List.assoc (parameter slots 0) results));
      prop "a pad and a selection of signed zeros keep the interpreter's bits"
        signed_zero_pads (fun (flip, fill, before, after, xs) ->
          let negative_zero x = x = 0. && Float.sign_bit x in
          cover "a -0. fill around elements"
            (negative_zero fill && before + after > 0);
          cover "a +0. fill around elements"
            ((not (negative_zero fill)) && before + after > 0);
          cover "a selection by the mask's negation" flip;
          cover "a -0. element" (Array.exists negative_zero xs);
          cover "a NaN element" (Array.exists Float.is_nan xs);
          padding_computed ~flip fill before after xs);
    ]

(* Aranges of a variable size *)

(* The operations of the kernel that adds a scalar of storage to an arange cut
   to [n <= 1024] elements, [n] a variable, at its greatest [n]. *)
let cut_arange_operations () =
  let n = Ops.variable "n" (`Int Bigint.one) (`Int (Bigint.of_int 1024)) in
  let n = Shape.bind n (`Int (Bigint.of_int 512)) in
  let cut u = Shape.shrink u [ Some (Int 0, Sym n) ] in
  let x = Shape.reshape (Ops.new_buffer ~slot:1 "CPU" 1 Int32) [] in
  let out = Ops.new_buffer ~slot:0 "CPU" 1024 Int32 in
  let value = Ops.add (cut (Shape.arange ~dtype:Int32 1024)) x in
  let sink = Ops.sink [ Ops.after out [ Ops.store (cut out) value ] ] in
  let p = Codegen.to_program (fst (scheduled sink)) x86 in
  match (kernel_info (Ops.nth p 0)).estimates with
  | Some { ops = Int n; _ } -> n
  | Some { ops = Sym n; _ } -> Dtype.Value.to_int (Ops.vmax n)
  | None -> invalid_arg "a program's estimates count its operations"

let cut_arange =
  test
    "an arange cut to a variable size and added to a scalar costs at most 20 \
     operations an element" (fun () ->
      at_most (1024 * 20) "operations" (cut_arange_operations ()))

(* NaN constants

   A NaN constant is stored with its bits: its sign and its payload, a
   signalling NaN staying one. *)

let word w = `Int (Bigint.of_int64_unsigned w)

(* The bits [dt] stores into each element of a kernel that stores the NaN of
   each word of [words]. *)
let stored_nans dt words =
  let out = Shape.param ~shape:[ Int (List.length words) ] 0 dt in
  let store i w =
    let nan = Dtype.bitcast (Dtype.unsigned dt) dt (word w) in
    Ops.store
      (Ops.index out [ Ops.int i ])
      (Ops.const ~dtype:dt (nan :> Dtype.const))
  in
  let sink = Ops.sink ~kernel:(Ops.kernel_info ()) (List.mapi store words) in
  let prg = Codegen.to_program sink (Lazy.force host) in
  Array.map
    (Dtype.bitcast dt (Dtype.unsigned dt))
    (List.assoc 0 (Run.on_host prg []))

let keeps_nan_bits (dt, words) =
  equal (array Dtypes.value)
    (Array.of_list (List.map word words))
    (stored_nans dt words)

let nan_constants =
  cases "a NaN constant is stored with its sign and payload"
    ~id:(fun (dt, _) -> Dtype.name dt)
    [
      (Dtype.Float16, [ 0x7e00L; 0xfe05L; 0x7d01L; 0xfc01L ]);
      (Float32, [ 0x7fc00000L; 0xffc00005L; 0x7f800001L; 0xff800003L ]);
      ( Float64,
        [
          0x7ff8000000000000L;
          0x7ff0000020000000L;
          0xfff8000000000001L;
          0xfff0000000000003L;
        ] );
    ]
    keeps_nan_bits

(* Casts to bfloat16

   A cast to bfloat16 from a type more precise than a float32 rounds once, from
   the exact value, where a cast through a float32 rounds twice: 2^40 + 2^32 + 1
   is 2^40 + 2^33 once, and 2^40 through the float32 2^40 + 2^32, a tie that
   rounds to even. A double just past a tie, 1 + 2^-8 + 2^-52 or a subnormal
   2^-134 + 2^-160, rounds away from it, where its float32 is the tie. Some
   rows, 2^40 + 1 and 2^40 + 2^32 + 2^24, round alike either way. *)

(* The kernel that stores into slot 0, of [dt], the cast of each of the [n]
   elements of slot 1, of [from], its lanes upcast by [lanes]. *)
let cast_to ?(lanes = 1) dt from n =
  let out = Shape.param ~shape:[ Int n ] 0 dt in
  let x = Shape.param ~shape:[ Int n ] 1 from in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let store =
    Ops.store (Ops.index out [ i ]) (Ops.cast (Ops.index x [ i ]) dt)
  in
  let opts =
    if lanes = 1 then []
    else
      [ Opt.Split { axis = 0; amount = lanes; target = Upcast; top = false } ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ store [ i ] ]

let rounds_once ?lanes dt (from, values) =
  let n = Array.length values in
  let prg = Codegen.to_program (cast_to ?lanes dt from n) (Lazy.force host) in
  equal (array Dtypes.value)
    (Array.map
       (fun v ->
         match Dtype.const dt v with
         | #Dtype.value as r -> r
         | `Invalid ->
             failf "%a is no %a" (Testable.pp Dtypes.value) v Dtype.pp dt)
       values)
    (List.assoc 0 (Run.on_host prg [ (1, values) ]))

let bfloat16_casts =
  let integers l =
    Array.of_list (List.map (fun s -> `Int (Bigint.of_string s)) l)
  in
  group "casts to bfloat16"
    [
      cases "an integer or a double rounds once on the host"
        ~id:(fun (dt, _) -> Dtype.name dt)
        [
          ( Dtype.Int64,
            integers
              [
                "1099511627777";
                "1103806595073";
                "-1103806595073";
                "16842753";
                "4629700416936869889";
              ] );
          (Dtype.Int32, integers [ "16842753"; "1077936129"; "-16842753" ]);
          (Dtype.Uint32, integers [ "2155872257" ]);
          (Dtype.Uint64, integers [ "9259400833873739777" ]);
          ( Dtype.Float64,
            [|
              `Float (1. +. 0x1p-8 +. 0x1p-40);
              `Float (-.(1. +. 0x1p-8 +. 0x1p-52));
              `Float 0x1.0101p40;
              `Float (0x1p-134 +. 0x1p-160);
            |] );
        ]
        (rounds_once Bfloat16);
    ]

(* Casts to half

   A cast to half from a double rounds once, from the exact value, where a cast
   through a float32 rounds twice: 1 + 2^-11 + 2^-40 is 1 + 2^-10 once, and 1
   through the float32 1 + 2^-11, a tie that rounds to even. The subnormal 2^-25
   + 2^-60 is 2^-24 once, and 0 through the float32 2^-25. *)

let half_casts =
  let doubles =
    [|
      `Float (1. +. 0x1p-11 +. 0x1p-40);
      `Float (-.(1. +. 0x1p-11 +. 0x1p-52));
      `Float (2048. +. 1. +. 0x1p-30);
      `Float (0x1p-25 +. 0x1p-60);
      `Float (-.(0x1p-25 +. 0x1p-60));
      `Float (65520. -. 0x1p-20);
      `Float (1. +. 0x1p-11);
      `Float 1e300;
    |]
  in
  cases "a double rounds once to half on the host"
    ~id:(fun lanes -> Printf.sprintf "in %d lanes" lanes)
    [ 1; 4; 8 ]
    (fun lanes -> rounds_once ~lanes Float16 (Float64, doubles))

(* Casts of 64-bit integers to float32

   A cast to float32 from a 64-bit integer rounds once, from the exact value,
   where a cast through a double rounds twice: 2^53 + 2^29 + 1 is 2^53 + 2^30
   once, and 2^53 through the double 2^53 + 2^29, a tie that rounds to even.
   2^63 - 2^38 - 1 is 2^63 - 2^39 once, and 2^63 through a double. Some rows
   round alike either way: ties, 2^53 + 3 * 2^29 to the even 2^53 + 2^31, and
   2^53 + 2^30 + 3 * 2^28, which is 2^53 + 2^31, not the 2^53 + 2^30 a rounding
   to odd keeps. Lanes cover the conversions a compiler packs into vectors. *)

let long_casts =
  (* Each integer and its float32, rounded once by hand: [m * 2^e] for the
     24-bit [m] nearest [x / 2^e], ties to the even [m]. *)
  let longs =
    [
      ( Dtype.Int64,
        [
          ("9007199791611905", 0x1.000002p53);
          ("-9007199791611905", -0x1.000002p53);
          ("1152921573326323713", 0x1.000002p60);
          ("9007201133789184", 0x1.000004p53);
          ("9007200865353728", 0x1.000004p53);
          ("9223371761976868863", 0x1.fffffep62);
          ("9223372036854775807", 0x1p63);
          ("-9223372036854775808", -0x1p63);
        ] );
      ( Dtype.Uint64,
        [
          ("18446744073709551615", 0x1p64);
          ("9223372586610589697", 0x1.000002p63);
          ("9007199791611905", 0x1.000002p53);
          ("9223373961000124416", 0x1.000004p63);
          ("18446743523953737727", 0x1.fffffep63);
          ("9223372036854775808", 0x1p63);
          ("9007199791611904", 0x1p53);
          ("1", 1.);
        ] );
    ]
  in
  let rounds_once lanes (from, rows) =
    let values =
      Array.of_list (List.map (fun (s, _) -> `Int (Bigint.of_string s)) rows)
    in
    let n = Array.length values in
    let prg =
      Codegen.to_program (cast_to ~lanes Float32 from n) (Lazy.force host)
    in
    equal (array Dtypes.value)
      (Array.of_list (List.map (fun (_, f) -> `Float f) rows))
      (List.assoc 0 (Run.on_host prg [ (1, values) ]))
  in
  cases "a 64-bit integer rounds once to float32 on the host"
    ~id:(fun (lanes, (dt, _)) ->
      Printf.sprintf "%s in %d lanes" (Dtype.name dt) lanes)
    (List.concat_map
       (fun lanes -> List.map (fun l -> (lanes, l)) longs)
       [ 1; 2; 4; 8 ])
    (fun (lanes, from) -> rounds_once lanes from)

(* Casts to an 8-bit float at its bounds

   A cast to Fp8e4m3 or Fp8e5m2 gives the value Dtype.truncate gives, folded,
   emulated or native: past the greatest finite value, Fp8e5m2's infinity from
   61440, the tie to even past 57344, and Fp8e4m3's 448, an infinity included. A
   kernel casts [fp8_values src] of each source type into both formats, and
   stores Fp8e5m2's infinities as constants into an Fp8e5m2 buffer, which a
   target writes through its own conversion. *)

(* Values compare as floats within a relative [1e-5] or an absolute [1e-6], a
   NaN equal to any NaN, and as themselves otherwise. *)
let near_value =
  let close = Testable.float_rel ~rel:1e-5 ~abs:1e-6 in
  Testable.make ~pp:(Testable.pp Dtypes.value) ~equal:(fun v0 v1 ->
      match (v0, v1) with
      | `Float x, `Float y ->
          (Float.is_nan x && Float.is_nan y) || Testable.equal close x y
      | v0, v1 -> Testable.equal Dtypes.value v0 v1)

let near_values = array near_value

(* [on_each_device law] is [law d] for the host and for each GPU, whose tests
   skip without one. *)
let on_each_device law =
  [
    group "on the host" [ law (fun () -> Rig.host) ];
    group "on each GPU"
      (List.map
         (fun kind -> group kind [ law (fun () -> Gpus.gpu kind) ])
         Gpus.kinds);
  ]

let fp8_sources = Dtype.[ Float32; Float64; Float16; Int32 ]

let fp8_values src =
  let floats =
    [
      448.;
      464. -. 0x1p-15;
      464.;
      464. +. 0x1p-15;
      480.;
      57344.;
      61440. -. 0x1p-8;
      61440.;
      61440. +. 0x1p-8;
      65536.;
      1e10;
      Float.infinity;
    ]
  in
  let xs =
    match (src : Dtype.t) with
    | Float64 -> floats @ [ Float.pred 61440.; Float.succ 61440.; 1e300 ]
    | Float16 -> [ 448.; 464.; 480.; 57344.; 61440.; 65504.; Float.infinity ]
    | Int32 ->
        [ 448.; 464.; 480.; 57344.; 61439.; 61440.; 65536.; 0x1p31 -. 1. ]
    | _ -> floats
  in
  let xs = xs @ List.map Float.neg xs in
  let xs = if Dtype.is_float src then Float.nan :: xs else xs in
  Array.of_list
    (List.map
       (fun x ->
         if Dtype.is_float src then Dtype.truncate src (`Float x)
         else `Int (Bigint.of_float x))
       xs)

(* A narrow type's elements move as the unsigned integers of their width, which
   an emulating target stores them as. *)
let held dt = if Dtype.equal dt Float16 then Dtype.Uint16 else dt

let fp8_kernel src n =
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let at slot dt = Ops.index (Shape.placeholder ~slot [ n ] dt) [ i ] in
  let x = at 2 (held src) in
  let x = if Dtype.equal (held src) src then x else Ops.bitcast x src in
  let code y = Ops.bitcast y Uint8 in
  let infinity s =
    Ops.float ~dtype:Fp8e5m2 (Float.copy_sign Float.infinity s)
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"fp8_casts" ~opts_to_apply:[] ())
    [
      Ops.end_
        (Ops.group
           [
             Ops.store (at 0 Uint8) (code (Ops.cast x Fp8e4m3));
             Ops.store (at 1 Uint8) (code (Ops.cast x Fp8e5m2));
             Ops.store (at 3 Fp8e5m2) (infinity 1.);
             Ops.store (at 4 Fp8e5m2) (infinity (-1.));
           ])
        [ i ];
    ]

let casts_to_fp8 d src =
  let supported = Renderer.supported_dtypes (Run.renderer d) in
  if Dtype.equal src Float64 && not (List.mem src supported) then
    skip ~reason:"no float64 on this target" ();
  let xs = fp8_values src in
  let n = Array.length xs in
  let prg = Codegen.to_program (fp8_kernel src n) (Run.renderer d) in
  let held_xs = Array.map (Dtype.bitcast src (held src)) xs in
  let held_xs = if Dtype.equal (held src) src then xs else held_xs in
  let out = Run.on d prg [ (2, held_xs) ] in
  (* An Fp8e5m2 buffer an emulating target holds as codes reads as bytes. *)
  let read dt slot =
    Array.map
      (function `Int _ as c -> Dtype.bitcast Uint8 dt c | v -> v)
      (List.assoc slot out)
  in
  let truncated dt = Array.map (Dtype.truncate dt) xs in
  let msg dt = Format.asprintf "%a to %a" Dtype.pp src Dtype.pp dt in
  equal ~msg:(msg Fp8e4m3) near_values (truncated Fp8e4m3) (read Fp8e4m3 0);
  equal ~msg:(msg Fp8e5m2) near_values (truncated Fp8e5m2) (read Fp8e5m2 1);
  equal ~msg:"an Fp8e5m2 infinity constant" near_values
    (Array.make n (`Float Float.infinity))
    (read Fp8e5m2 3);
  equal ~msg:"an Fp8e5m2 negative infinity constant" near_values
    (Array.make n (`Float Float.neg_infinity))
    (read Fp8e5m2 4)

let fp8_cases name d =
  cases name ~id:Dtype.name fp8_sources (fun src -> casts_to_fp8 (d ()) src)

let fp8_casts =
  group "casts to an 8-bit float"
    (on_each_device
       (fp8_cases "give the value Dtype.truncate gives, at the formats' bounds"))

(* Sums of products of 8-bit floats

   Each entry of a product of matrices is 4096 and then 255 terms of 1/128, a
   sum that float32 holds. A core that drops what is below 2^-13 of its sum
   stays at 4096. At this size, one tensor core's sum goes into the next on
   CUDA. *)

let products_of_fp8 d dt =
  let size = 128 and inner = 256 in
  let factor small =
    Array.init (size * inner) (fun at ->
        `Float (if at mod inner = 0 then 64. else small))
  in
  let sink =
    let open Ops.O in
    let over axis size = Ops.range ~axis_type:Weak (Int size) [ axis ] in
    let k = over 0 inner and row = over 1 size and column = over 2 size in
    let param slot length dt = Shape.param ~shape:[ Int length ] slot dt in
    let of_line slot line =
      let x = param slot Stdlib.(size * inner) dt in
      Ops.cast (Ops.index x [ (line * int inner) + k ]) Float32
    in
    let sum = Ops.reduce (of_line 1 row * of_line 2 column) Add [ k ] in
    let out = param 0 Stdlib.(size * size) Float32 in
    let store = Ops.store (Ops.index out [ (row * int size) + column ]) sum in
    Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ store [ row; column ] ]
  in
  let prg = Codegen.to_program sink (Run.renderer d) in
  let factors = [ (1, factor 0.125); (2, factor 0.0625) ] in
  let want = 4096. +. (Float.of_int (inner - 1) /. 128.) in
  equal (list near_value)
    [ `Float want ]
    (List.sort_uniq compare
       (Array.to_list (List.assoc 0 (Run.on d prg factors))))

let fp8_products =
  group "a product of matrices of 8-bit floats"
    (List.map
       (fun kind ->
         cases (Printf.sprintf "keeps its small terms, on %s" kind)
           ~id:Dtype.name Dtype.fp8_ocp (fun dt ->
             products_of_fp8 (Gpus.gpu kind) dt))
       Gpus.kinds)

(* Selections between bfloat16 vectors *)

(* The kernel that stores into slot 0, of bfloat16, element [i] of slot 2 where
   element [i] of slot 1 is above 0, and of slot 3 elsewhere, over [n] elements,
   upcast by [n]: one selection between vectors of [n] lanes. *)
let select_bfloat16 n =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int n ] 0 Bfloat16 in
  let c = Shape.param ~shape:[ Int n ] 1 Float32 in
  let a = Shape.param ~shape:[ Int n ] 2 Bfloat16 in
  let b = Shape.param ~shape:[ Int n ] 3 Bfloat16 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let pick =
    Ops.where
      (Ops.index c [ i ] > float 0.)
      (Ops.index a [ i ]) (Ops.index b [ i ])
  in
  let k =
    Ops.sink ~kernel:(Ops.kernel_info ())
      [ Ops.end_ (Ops.store (Ops.index out [ i ]) pick) [ i ] ]
  in
  let upcast =
    Opt.Split { axis = 0; amount = n; target = Upcast; top = false }
  in
  Ops.replace k
    ~arg:(Kernel { (kernel_info k) with opts_to_apply = Some [ upcast ] })

let selects_bfloat16_lanes () =
  let float_list l = float_values (Array.of_list l) in
  let c = float_list [ 1.; -1.; 0.; 2.; -3.; 4.; -0.5; 0.5 ]
  and a = float_list [ 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. ]
  and b = float_list [ -1.; -2.; -3.; -4.; -5.; -6.; -7.; -8. ] in
  let prg = Codegen.to_program (select_bfloat16 8) (Lazy.force host) in
  equal (array Dtypes.value)
    (float_list [ 1.; -2.; -3.; 4.; -5.; 6.; -7.; 8. ])
    (List.assoc 0 (Run.on_host prg [ (1, c); (2, a); (3, b) ]))

(* Gated bfloat16 loads *)

(* The kernel that stores into slot 0, of bfloat16, element [k] of slot 1 where
   [k < n] and 0 elsewhere, [k] being element [i] of slot 2, over [n] elements:
   a load gated by data, whose alternative is a bfloat16 zero. *)
let take_bfloat16 n =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int n ] 0 Bfloat16 in
  let x = Shape.param ~shape:[ Int n ] 1 Bfloat16 in
  let ids = Shape.param ~shape:[ Int n ] 2 Int32 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let k = Ops.index ids [ i ] in
  let inside = k < int n in
  let read = Ops.index x [ Shape.valid k inside ] in
  let taken = Ops.where inside read (Ops.float ~dtype:Bfloat16 0.) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) taken) [ i ] ]

let takes_bfloat16 () =
  let float_list l = float_values (Array.of_list l) in
  let int_list l = int_values l in
  let prg = Codegen.to_program (take_bfloat16 4) (Lazy.force host) in
  equal (array Dtypes.value)
    (float_list [ 3.; 0.; 1.; 0. ])
    (List.assoc 0
       (Run.on_host prg
          [ (1, float_list [ 1.; 2.; 3.; 4. ]); (2, int_list [ 2; 7; 0; 9 ]) ]))

(* Lanes all Invalid *)

(* rune's fold of a float32 [4; 1] to [3; 1], kernel [2; 2], dilation [2; 2] and
   padding [(0, 0); (1, 1)], every window of the second axis in the padding.
   Upcast, every lane of its gated index is Invalid; the lanes are an Invalid
   expanded to their width, so the reshape and the permute that arranged them
   keep it. *)
let invalid_lanes_kernel () =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 3 ] 0 Float32 in
  let x = Shape.param ~shape:[ Int 4 ] 1 Float32 in
  let o = Ops.range ~axis_type:Weak (Int 3) [ 2 ] in
  let r0 = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let r1 = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
  let j = (r0 * int 3) + o and k = (r1 * int 3) + int 1 in
  let inside = (r1 < int 3) land (j < int 10) in
  let gate =
    (j < int 10)
    land (r1 < int 3)
    land ((j % int 5 < int 1) land (k % int 5 < int 1))
  in
  let at = (j // int 5 * int 2) + (k // int 5) in
  let read = Ops.index x [ Shape.valid at inside ] in
  let zero = Ops.float ~dtype:Float32 0. in
  let sum = Ops.reduce (Ops.where gate read zero) Op.Add [ r0; r1 ] + zero in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ o ]) sum) [ o ] ]

let invalid_lanes =
  group "lanes all Invalid"
    [
      test "a kernel whose upcast lanes all read an Invalid index sums to zero"
        (fun () ->
          let prg =
            Codegen.to_program (invalid_lanes_kernel ()) (Lazy.force host)
          in
          let x = Array.init 4 (fun j -> `Float (float_of_int (j + 1))) in
          equal (array Dtypes.value)
            (Array.make 3 (`Float 0.))
            (List.assoc 0 (Run.on_host prg [ (1, x) ])));
    ]

(* Squares that wrap *)

(* The kernel that stores into slot 0 [(x * c) * (x * c)] of element [i] of slot
   1, over 8 elements of [dtype], with [opts]. *)
let square_kernel ~opts dtype c =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 8 ] 0 dtype in
  let x = Shape.param ~shape:[ Int 8 ] 1 dtype in
  let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let c = Ops.const ~dtype (`Int c) in
  let p = Ops.index x [ i ] * c in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) (p * p)) [ i ] ]

(* [c * c] is a multiple of [2^bits] where [c] is [2^(bits / 2)] or the greatest
   power of two, so each square wraps to 0, a lane at a time or 8 lanes at
   once. *)
let squares dtype =
  let upcast =
    Opt.Split { axis = 0; amount = 0; target = Upcast; top = false }
  in
  let power k = Bigint.shift_left Bigint.one k in
  let bits = Dtype.bitsize dtype in
  let top =
    match Dtype.min dtype with
    | `Int z when Bigint.sign z < 0 -> z
    | _ -> power (bits - 1)
  in
  List.concat_map
    (fun c ->
      [
        (c, [], square_kernel ~opts:[] dtype c);
        (c, [ upcast ], square_kernel ~opts:[ upcast ] dtype c);
      ])
    [ power (bits / 2); top ]

let square_wraps dtype =
  List.iter
    (fun (c, opts, k) ->
      let prg = Codegen.to_program k (Lazy.force host) in
      let msg =
        Format.asprintf "times %s, %d opts" (Bigint.to_string c)
          (List.length opts)
      in
      equal ~msg (array Dtypes.value)
        (Array.make 8 (`Int Bigint.zero))
        (List.assoc 0 (Run.on_host prg [ (1, iota_values 8) ])))
    (squares dtype)

(* The kernel that stores into slot 0 [x * c0 + x * c1] of element [i] of slot
   1, over 8 elements of [dtype], [c0] and [c1] weak. *)
let like_terms_kernel dtype c0 c1 =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 8 ] 0 dtype in
  let x = Shape.param ~shape:[ Int 8 ] 1 dtype in
  let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let v = Ops.index x [ i ] in
  let s = (v * Ops.const c0) + (v * Ops.const c1) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) s) [ i ] ]

(* Like terms whose weak factors sum past the width, the greatest value and 3 or
   2^(bits - 1) + 1 and 2^(bits - 1) + 3: the sum of the products, which wraps,
   is [x * (c0 + c1)] at the width. *)
let like_terms dtype =
  let bits = Dtype.bitsize dtype in
  let _, hi = Dtypes.int_bounds dtype in
  let half = Bigint.shift_left Bigint.one (bits - 1) in
  List.map
    (fun (c0, c1) -> (c0, c1, like_terms_kernel dtype (`Int c0) (`Int c1)))
    Bigint.[ (hi, of_int 3); (succ half, half + of_int 3) ]

let like_terms_wrap dtype =
  List.iter
    (fun (c0, c1, k) ->
      let prg = Codegen.to_program k (Lazy.force host) in
      let expected =
        Array.init 8 (fun j ->
            Dtype.truncate dtype (`Int Bigint.(of_int j * (c0 + c1))))
      in
      let msg =
        Format.asprintf "x * %s + x * %s" (Bigint.to_string c0)
          (Bigint.to_string c1)
      in
      equal ~msg (array Dtypes.value) expected
        (List.assoc 0 (Run.on_host prg [ (1, iota_values 8) ])))
    (like_terms dtype)

(* The kernel that stores into slot [k] the [k]th of [ops] of [x] and [c] at
   element [i] of [x], slot 4, over 8 elements of [dtype], [c] weak, with
   [opts]. *)
let divide_kernel ~opts dtype ops c =
  let x = Shape.param ~shape:[ Int 8 ] 4 dtype in
  let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let store k op =
    let out = Shape.param ~shape:[ Int 8 ] k dtype in
    let q = Ops.alu (Ops.index x [ i ]) op [ Ops.const (`Int c) ] in
    Ops.store (Ops.index out [ i ]) q
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ (Ops.group (List.mapi store ops)) [ i ] ]

(* A weak divisor past the width, above or below it, divides as its value in the
   dividend's type, a lane at a time or 8 lanes at once: on int8, 128 is -128,
   and on uint8, -3 is 253. *)
let division_ops =
  [
    (Op.Div, Bigint.floordiv);
    (Op.Mod, fun n d -> Bigint.(n - (d * floordiv n d)));
    (Op.Truncdiv, Bigint.div);
    (Op.Truncmod, Bigint.rem);
  ]

(* Each weak divisor of [dtype] past its width, with its value at [dtype] and
   the kernel of each of [division_ops] by it, a lane at a time or upcast. *)
let divisor_kernels dtype =
  let upcast =
    Opt.Split { axis = 0; amount = 0; target = Upcast; top = false }
  in
  let bits = Dtype.bitsize dtype in
  let half = Bigint.shift_left Bigint.one (bits - 1) in
  let wide = Bigint.shift_left Bigint.one bits in
  List.concat_map
    (fun c ->
      let d =
        match Dtype.truncate dtype (`Int c) with
        | `Int d -> d
        | _ -> failwith "an integer type truncates to an integer"
      in
      List.map
        (fun opts ->
          (c, d, opts, divide_kernel ~opts dtype (List.map fst division_ops) c))
        [ []; [ upcast ] ])
    Bigint.
      [
        half; half + of_int 3; wide - of_int 3; wide + of_int 7; neg (succ half);
      ]

let divisors_wrap dtype =
  let lo, hi = Dtypes.int_bounds dtype in
  let half = Bigint.shift_left Bigint.one (Dtype.bitsize dtype - 1) in
  let xs =
    if Dtype.is_unsigned dtype then
      Bigint.[ zero; one; of_int 2; of_int 7; of_int 100; half; pred hi; hi ]
    else Bigint.[ lo; succ lo; minus_one; zero; one; of_int 7; pred hi; hi ]
  in
  let x = Array.of_list (List.map (fun n -> `Int n) xs) in
  List.iter
    (fun (c, d, opts, k) ->
      let prg = Codegen.to_program k (Lazy.force host) in
      let outs = Run.on_host prg [ (4, x) ] in
      List.iteri
        (fun slot (op, f) ->
          let msg =
            Format.asprintf "x %a %s, %d opts" Op.pp op (Bigint.to_string c)
              (List.length opts)
          in
          equal ~msg (array Dtypes.value)
            (Array.of_list
               (List.map (fun n -> Dtype.truncate dtype (`Int (f n d))) xs))
            (List.assoc slot outs))
        division_ops)
    (divisor_kernels dtype)

(* The kernel that stores into slot [k] the [k]th of [cases], an operation and a
   literal, of [x] at element [i], slot [Array.length cases], [left] putting the
   literal first. A comparison stores a bool. *)
let literal_kernel dtype ~left cases =
  let n = Ops.Int 12 in
  let x = Shape.param ~shape:[ n ] (Array.length cases) dtype in
  let i = Ops.range ~axis_type:Weak n [ 0 ] in
  let store k (op, c) =
    let dt =
      if List.mem op Op.[ Cmplt; Cmpne; Cmpeq ] then Dtype.Bool else dtype
    in
    let out = Shape.param ~shape:[ n ] k dt in
    let lit = Ops.const (`Int c) and xv = Ops.index x [ i ] in
    Ops.store (Ops.index out [ i ])
      (if left then Ops.v op ~src:[ lit; xv ] else Ops.v op ~src:[ xv; lit ])
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.group (List.mapi store (Array.to_list cases))) [ i ] ]

let int_samples dtype =
  let lo, hi = Dtypes.int_bounds dtype in
  let picks =
    Bigint.
      [
        lo;
        succ lo;
        minus_one;
        zero;
        one;
        of_int 2;
        of_int 7;
        of_int 100;
        pred hi;
        hi;
      ]
  in
  let held = List.filter (fun z -> Bigint.geq z lo && Bigint.leq z hi) picks in
  let held = List.sort_uniq Bigint.compare held in
  Array.init 12 (fun i -> `Int (List.nth held (min i (List.length held - 1))))

(* A literal holds its value at the type of the operation that reads it, so a
   program computes the same as with that value written: every operation that
   reads a literal, at -1, at the bounds and past them. *)
let literal_ops =
  Op.
    [
      Add;
      Sub;
      Mul;
      And;
      Or;
      Xor;
      Max;
      Div;
      Mod;
      Truncdiv;
      Truncmod;
      Cmplt;
      Cmpne;
      Cmpeq;
    ]

(* The literals of [dtype]'s check, each operation by each, and the kernels that
   put them right then left. *)
let literal_cases dtype =
  let lo, hi = Dtypes.int_bounds dtype in
  let wide = Bigint.shift_left Bigint.one (Dtype.bitsize dtype) in
  let literals =
    Bigint.
      [
        minus_one;
        lo;
        pred lo;
        hi;
        succ hi;
        pred wide;
        wide;
        succ wide;
        neg wide;
      ]
  in
  Array.of_list
    (List.concat_map
       (fun c -> List.map (fun op -> (op, c)) literal_ops)
       literals)

let literal_kernels dtype =
  List.map
    (fun left -> (left, literal_kernel dtype ~left (literal_cases dtype)))
    [ false; true ]

let literals_compute dtype =
  let xs = int_samples dtype in
  let result = function
    | Op.Cmplt | Op.Cmpne | Op.Cmpeq -> Dtype.Bool
    | _ -> dtype
  in
  List.iter
    (fun (left, k) ->
      let cases = literal_cases dtype in
      let prg = Codegen.to_program k (Lazy.force host) in
      let outs = Run.on_host prg [ (Array.length cases, xs) ] in
      Array.iteri
        (fun slot (op, c) ->
          let w = (Dtype.truncate dtype (`Int c) :> Dtype.const) in
          let got = List.assoc slot outs in
          Array.iteri
            (fun j x ->
              let args =
                if left then [ w; (x :> Dtype.const) ]
                else [ (x :> Dtype.const); w ]
              in
              match Ops.exec_alu op (result op) args with
              | #Dtype.value as want ->
                  equal
                    ~msg:
                      (Format.asprintf "%s %a %s"
                         (Bigint.to_string (Dtype.Value.to_z x))
                         Op.pp op (Bigint.to_string c))
                    Dtypes.value (Run.stored want) got.(j)
              | _ -> ())
            xs)
        cases)
    (literal_kernels dtype)

(* A literal at 0 modulo a 32-bit type: the product and conjunction fold to 0
   before the kernel is vectorized, as a 0 written directly does. *)
let zero_at_the_width () =
  List.iter
    (fun dtype ->
      let c = Bigint.shift_left Bigint.one 32 in
      let cases = [| (Op.Mul, c); (Op.And, c) |] in
      let prg =
        Codegen.to_program
          (literal_kernel dtype ~left:false cases)
          (Lazy.force host)
      in
      let xs = int_samples dtype in
      let outs = Run.on_host prg [ (Array.length cases, xs) ] in
      Array.iteri
        (fun slot _ ->
          equal
            ~msg:(Format.asprintf "%a slot %d" Dtype.pp dtype slot)
            (array Dtypes.value)
            (Array.make 12 (`Int Bigint.zero))
            (List.assoc slot outs))
        cases)
    Dtype.[ Int32; Uint32 ]

(* A shift built by [Ops.shl] keeps a weak expression's count weak, a number its
   operand's type cannot wrap: [w + 3] at [w = 253] counts 256, and shifts a
   uint8 to 0, not by 0. *)
let shift_count_kernel shifted =
  let n = Ops.Int 12 in
  let x = Shape.param ~shape:[ n ] 1 Dtype.Uint8 in
  let i = Ops.range ~axis_type:Weak n [ 0 ] in
  let out = Shape.param ~shape:[ n ] 0 Dtype.Uint8 in
  let w = Ops.variable "w" (`Int Bigint.zero) (`Int (Bigint.of_int 1000)) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store (Ops.index out [ i ])
           (shifted (Ops.index x [ i ]) Ops.O.(w + int 3)))
        [ i ];
    ]

let shift_counts_stay_numbers () =
  let xs = Array.make 12 (`Int (Bigint.of_int 5)) in
  let run shifted =
    let prg =
      Codegen.to_program (shift_count_kernel shifted) (Lazy.force host)
    in
    (List.assoc 0 (Run.on_host ~vars:[ ("w", 253) ] prg [ (1, xs) ])).(0)
  in
  let zero = `Int Bigint.zero in
  equal ~msg:"Ops.shl" Dtypes.value zero (run Ops.shl);
  equal ~msg:"Ops.shr" Dtypes.value zero (run Ops.shr);
  equal ~msg:"O.lsl" Dtypes.value zero (run Ops.O.( lsl ));
  equal ~msg:"O.lsr" Dtypes.value zero (run Ops.O.( lsr ))

(* A count [w * w] reaches 2^64 at [w = 2^32], which no machine integer holds:
   the program is refused. All past the width, it is the width, and is 0. *)
let shift_counts_past_64_bits () =
  let big =
    Ops.variable "b" (`Int Bigint.zero) (`Int (Bigint.shift_left Bigint.one 40))
  in
  let count w = Ops.O.(w * w) in
  let kernel c = shift_count_kernel (fun x _ -> Ops.shl x c) in
  raises_match (Exn.invalid_arg ~sub:"shift count past 64 bits") (fun () ->
      Codegen.to_program (kernel (count big)) (Lazy.force host));
  let past =
    Ops.O.(count big + Ops.const (`Int (Bigint.shift_left Bigint.one 70)))
  in
  let prg = Codegen.to_program (kernel past) (Lazy.force host) in
  let xs = Array.make 12 (`Int (Bigint.of_int 5)) in
  equal ~msg:"all past the width" Dtypes.value (`Int Bigint.zero)
    (List.assoc 0 (Run.on_host ~vars:[ ("b", 1) ] prg [ (1, xs) ])).(0)

let of_int dt n = Dtype.truncate dt (`Int (Bigint.of_int n))

(* The least and greatest values, their neighbours, and -1 to 2. *)
let edges dt =
  let near v d = Dtype.truncate dt Dtype.Value.(v + of_int d) in
  [
    Dtype.min dt;
    near (Dtype.min dt) 1;
    of_int dt (-1);
    of_int dt 0;
    of_int dt 1;
    of_int dt 2;
    near (Dtype.max dt) (-1);
    Dtype.max dt;
  ]

(* Shifts by counts of any size

   A count is a number of bits, not a value of its operand's type: a weak
   literal or a weak expression past the type's range, or past the width, must
   not wrap there. Written against what a count means: past the width of [dt] a
   left shift is 0 and a right shift the sign fill; below it, [x 2^k] modulo
   [2^w] and the floor of [x / 2^k]. [shifted] computes it on the type's
   bits. *)

let shifted dt op x k : Dtype.value =
  let past = Bigint.geq k (Bigint.of_int (Dtype.bitsize dt)) in
  match (op : Op.t) with
  | Shl when past -> `Int Bigint.zero
  | Shl -> Dtype.truncate dt (`Int (Bigint.shift_left x (Bigint.to_int k)))
  | _ when past ->
      `Int (if Bigint.sign x < 0 then Bigint.minus_one else Bigint.zero)
  | _ -> `Int (Bigint.shift_right x (Bigint.to_int k))

(* A power of two and its neighbours. *)
let around p = Bigint.[ pred p; p; succ p ]
let power n = Bigint.shift_left Bigint.one n

(* Counts either side of the width and of 2^8, 2^16, 2^32, 2^63 and 2^64. *)
let count_literals dt =
  let w = Bigint.of_int (Dtype.bitsize dt) in
  List.sort_uniq Bigint.compare
    (List.concat_map around (w :: List.map power [ 8; 16; 32; 63; 64 ]))

(* A weak expression [v + c - 2], at [v] = 2. *)
let count_expressions dt =
  let two = Bigint.of_int 2 in
  List.filter (fun c -> Bigint.geq c two) (count_literals dt)

let shift_lanes = 8
let wide_bound = max_int - 1

let v_name = "shift_v"
and wide_name = "shift_wide"

(* The kernel's shifts: literal counts, weak expressions [v + c - 2] of a
   variable bound at 2, and [wide + 1] of a variable whose bounds exceed every
   type's width but a 64-bit one's. Its slot 0 holds the shifted values. *)
let shift_counts_kernel dt =
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int shift_lanes) [ 0 ] in
  let at slot = Ops.index (Shape.placeholder ~slot [ shift_lanes ] dt) [ i ] in
  let x = at 0 in
  let lit c = Ops.const (`Int c) in
  let v = Ops.variable v_name (`Int Bigint.zero) (`Int (Bigint.of_int 3)) in
  let wide =
    Ops.variable wide_name (`Int Bigint.zero) (`Int (Bigint.of_int wide_bound))
  in
  let expr c = v + lit (Bigint.sub c (Bigint.of_int 2)) in
  let wide_count = wide + Ops.int 1 in
  let ops = Op.[ Shl; Shr ] in
  let shifts k = List.map (fun o -> Ops.alu x o [ k ]) ops in
  let values =
    List.concat_map (fun c -> shifts (lit c)) (count_literals dt)
    @ List.concat_map (fun c -> shifts (expr c)) (count_expressions dt)
    @ shifts wide_count
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"shift_counts" ~opts_to_apply:[] ())
    [
      Ops.end_
        (Ops.group (List.mapi (fun j v -> Ops.store (at (succ j)) v) values))
        [ i ];
    ]

(* Each store's reference, in slot order, as [shift_counts_kernel dt] writes
   them. *)
let shift_counts_references dt ~wide =
  let ops = Op.[ Shl; Shr ] in
  let each c = List.map (fun o -> (o, c)) ops in
  List.concat_map each (count_literals dt)
  @ List.concat_map each (count_expressions dt)
  @ each (Bigint.of_int (wide + 1))

let shift_counts_program =
  let compiled = Hashtbl.create 16 in
  fun d dt ->
    let key = (Run.target d, dt) in
    match Hashtbl.find_opt compiled key with
    | Some prg -> prg
    | None ->
        let prg =
          Codegen.to_program (shift_counts_kernel dt) (Run.renderer d)
        in
        Hashtbl.replace compiled key prg;
        prg

let shift_counts_compute d (dt, xs, wide) =
  let w = Dtype.bitsize dt in
  let shifted_by o c x = shifted dt o (Dtype.Value.to_z x) c in
  let references = shift_counts_references dt ~wide in
  let count_past =
    List.exists (fun (_, c) -> Bigint.geq c (Bigint.of_int w)) references
  in
  cover "a count at or past the width" count_past;
  cover "a signed type" (List.mem dt Dtype.sints);
  cover "an unsigned type" (Dtype.is_unsigned dt);
  cover "a variable count past the width" (wide + 1 >= w);
  let vars = [ (v_name, 2); (wide_name, wide) ] in
  let zeros = Array.make shift_lanes (of_int dt 0) in
  let in_buffers =
    (0, xs) :: List.mapi (fun j _ -> (j + 1, zeros)) references
  in
  let out = Run.on d ~vars (shift_counts_program d dt) in_buffers in
  let expected (o, c) = Array.map (shifted_by o c) xs in
  List.iteri
    (fun j r ->
      let o, c = r in
      let msg =
        Format.asprintf "%a %a by %s" Dtype.pp dt Op.pp o (Bigint.to_string c)
      in
      equal ~msg near_values (expected r) (List.assoc (j + 1) out))
    references;
  (* The same kernel through the interpreter. *)
  let bound =
    [ (v_name, `Int (Bigint.of_int 2)); (wide_name, `Int (Bigint.of_int wide)) ]
  in
  let writes =
    Interpreter.writes ~vars:bound ~buffers:[ (0, xs) ] (shift_counts_kernel dt)
  in
  let want =
    List.concat
      (List.mapi
         (fun j r ->
           Array.to_list (Array.mapi (fun i v -> (j + 1, i, v)) (expected r)))
         references)
  in
  let pp_write ppf (s, i, v) =
    Format.fprintf ppf "(%d,%d,%a)" s i Dtype.pp_const (v :> Dtype.const)
  in
  equal
    ~msg:(Format.asprintf "%a through the interpreter" Dtype.pp dt)
    (Testable.list (Testable.make ~pp:pp_write ~equal:( = )))
    want writes

let shift_counts_gen =
  let open Gen in
  let* dt = of_list ~pp:Dtype.pp Dtype.ints in
  let e = edges dt in
  let any = map (of_int dt) int in
  let+ xs =
    array ~size:(constant shift_lanes) (frequency [ (3, of_list e); (1, any) ])
  and+ wide =
    frequency
      [
        ( 3,
          of_list
            (List.map
               (fun c -> c - 1)
               [
                 Dtype.bitsize dt - 1;
                 Dtype.bitsize dt;
                 Dtype.bitsize dt + 1;
                 256;
                 65536;
                 1 lsl 32;
                 1 lsl 40;
               ]) );
        (1, int_range 0 wide_bound);
      ]
  in
  (dt, xs, wide)

let shift_counts_prop name d =
  prop name ~count:40
    (Gen.with_pp
       (fun ppf (dt, xs, wide) ->
         Format.fprintf ppf "%a, wide %d: %a" Dtype.pp dt wide
           (Testable.pp (array Dtypes.value))
           xs)
       shift_counts_gen)
    (fun c -> shift_counts_compute (d ()) c)

let square_wrapping =
  let by_type name kernels check =
    cases name ~id:Dtype.name integer_types
      (compiled_table kernels integer_types check)
  in
  group "constants past the width"
    ([
       by_type "a square of a product whose constant squares to 0 is 0"
         (fun dt -> List.map (fun (_, _, k) -> k) (squares dt))
         square_wraps;
       by_type "like terms whose factors sum past the width wrap"
         (fun dt -> List.map (fun (_, _, k) -> k) (like_terms dt))
         like_terms_wrap;
       by_type "a weak divisor past the width divides as its value there"
         (fun dt -> List.map (fun (_, _, _, k) -> k) (divisor_kernels dt))
         divisors_wrap;
       by_type "a literal computes as its value at the operation's type"
         (fun dt -> List.map snd (literal_kernels dt))
         literals_compute;
       test "a product or conjunction by a literal that is 0 at its type is 0"
         zero_at_the_width;
       test "a shift by a weak expression count keeps the count whole"
         shift_counts_stay_numbers;
       test "a shift by a weak count past 64 bits is refused or past the width"
         shift_counts_past_64_bits;
     ]
    @ on_each_device
        (shift_counts_prop
           "a shift by a literal or weak count of any size computes the shift")
    )

(* Accumulators of a count of lanes that is no power of two *)

let odd_lanes = [ 3; 5; 6; 7 ]

(* The greatest values of rows of [x], of type [dt] and 64 to a row: of the
   first 3 rows, the first 5, the first 6 and the first 7, each group in an
   accumulator of its own, side by side in one loop. *)
let side_by_side_kernel dt =
  let x = Shape.param ~shape:[ Int (7 * 64) ] 4 dt in
  let r = Ops.range ~axis_type:Weak (Int 64) [ 0 ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
    (List.mapi
       (fun slot n ->
         let l = Ops.range ~axis_type:Upcast (Int n) [ slot + 1 ] in
         let out = Shape.param ~shape:[ Int n ] slot dt in
         let at = Ops.O.((l * Ops.int 64) + r) in
         let greatest = Ops.reduce (Ops.index x [ at ]) Op.Max [ r ] in
         Ops.end_ (Ops.store (Ops.index out [ l ]) greatest) [ l ])
       odd_lanes)

let odd_accumulators =
  cases
    "accumulators of 3, 5, 6 and 7 lanes side by side hold each lane's \
     greatest value, of"
    ~id:(Format.asprintf "%a" Dtype.pp)
    Dtype.[ Float32; Int32; Int64; Float64; Bool ]
    (fun dt ->
      let prg = Codegen.to_program (side_by_side_kernel dt) (Lazy.force host) in
      (* A row's greatest value stands alone in it, at a place of its own; the
         boolean rows 0, 3 and 6 hold a true one. *)
      let value row j =
        let top = j = (row * 9) + 1 in
        if Dtype.is_bool dt then `Bool (top && row mod 3 = 0)
        else
          let v = if top then 100 + row else -(j + 1) in
          if Dtype.is_float dt then `Float (float_of_int v)
          else `Int (Bigint.of_int v)
      in
      let x = Array.init (7 * 64) (fun i -> value (i / 64) (i mod 64)) in
      let outputs = Run.on_host prg [ (4, x) ] in
      List.iteri
        (fun slot n ->
          equal (array Dtypes.value)
            (Array.init n (fun row -> Run.stored (value row ((row * 9) + 1))))
            (List.assoc slot outputs))
        odd_lanes)

(* An accumulator no lane adds to *)

(* [x] summed into each element [l] of three, where [l² mod 3 = 2]. No [l]
   satisfies it, but only a lane of [l] upcast whole, of one [l], shows it: each
   lane's addition to the accumulator folds to adding 0. *)
let unselected_sum_kernel () =
  let open Ops.O in
  let upcast =
    Opt.Split { axis = 0; amount = 0; target = Upcast; top = false }
  in
  let out = Shape.param ~shape:[ Int 3 ] 0 Int32 in
  let x = Shape.param ~shape:[ Int 64 ] 1 Int32 in
  let l = Ops.range ~axis_type:Weak (Int 3) [ 1 ] in
  let r = Ops.range ~axis_type:Weak (Int 64) [ 0 ] in
  let gate = l * l % int 3 > int 1 in
  let value = Ops.where gate (Ops.index x [ r ]) (Ops.int ~dtype:Int32 0) in
  let sum = Ops.reduce value Op.Add [ r ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[ upcast ] ())
    [ Ops.end_ (Ops.store (Ops.index out [ l ]) sum) [ l ] ]

(* The register elements [prg]'s instructions load before any stores them, by
   constant index; an element at a computed index is left out. *)
let unwritten_reads prg =
  let element u =
    let at = Ops.nth u 0 in
    let b = Ops.buf_uop at and i = Ops.nth at 1 in
    if Ops.addrspace b = Some Dtype.Reg && Ops.vmin i = Ops.vmax i then
      Some (b, Ops.vmin i)
    else None
  in
  let accessed u =
    if (is Op.Load u || is Op.Store u) && is Op.Index (Ops.nth u 0) then
      element u
    else None
  in
  let written = ref [] in
  let unwritten (b, i) =
    not (List.exists (fun (b', i') -> b' == b && i' = i) !written)
  in
  List.filter_map
    (fun u ->
      match accessed u with
      | Some e when is Op.Store u ->
          written := e :: !written;
          None
      | Some (b, i) when unwritten (b, i) -> Some i
      | _ -> None)
    (Ops.src (Ops.nth prg 1))

(* An unwritten register can hold 0, so only the first test fails whenever the
   initial store is lost; the second states the value. *)
let unselected_sum =
  group "an accumulator no lane adds to"
    [
      test "is stored before it is read" (fun () ->
          let prg =
            Codegen.to_program (unselected_sum_kernel ()) (Lazy.force host)
          in
          equal (list Dtypes.value) [] (unwritten_reads prg));
      test "sums to zero" (fun () ->
          let prg =
            Codegen.to_program (unselected_sum_kernel ()) (Lazy.force host)
          in
          let x = Array.init 64 (fun j -> `Int (Bigint.of_int (j + 1))) in
          equal (array Dtypes.value)
            (Array.make 3 (`Int Bigint.zero))
            (List.assoc 0 (Run.on_host prg [ (1, x) ])));
    ]

(* Stores a kernel orders before others *)

let stored_on_host kernel =
  List.assoc 0 (Run.on_host (Codegen.to_program kernel (Lazy.force host)) [])

(* [a.(0)] gets 7 before a constant 1, which indexes the store of 9 into [a],
   directly or as the bound of a loop of one trip that stores at [r + 1]. *)
let store_behind_constant ~loop =
  let open Ops.O in
  let a = Shape.param ~shape:[ Int 2 ] 0 Int32 in
  let seven = Ops.store (Ops.index a [ int 0 ]) (Ops.int ~dtype:Int32 7) in
  let one = Ops.after (int 1) [ seven ] in
  let nine at = Ops.store (Ops.index a [ at ]) (Ops.int ~dtype:Int32 9) in
  let stored =
    if loop then
      let r = Ops.range ~axis_type:Loop (Sym one) [ 0 ] in
      Ops.end_ (nine (r + int 1)) [ r ]
    else nine one
  in
  Ops.sink ~kernel:(Ops.kernel_info ~opts_to_apply:[] ()) [ stored ]

(* A store that folds away, ordered after [a.(0)] getting 7: [f a s] stores
   through [s], [a] after that store. *)
let folded_store f =
  let a = Shape.param ~shape:[ Int 3 ] 0 Int32 in
  let seven = Ops.store (Ops.index a [ Ops.int 0 ]) (Ops.int ~dtype:Int32 7) in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
    [ f a (Ops.after a [ seven ]) ]

let folded_stores =
  let at s i = Ops.index s [ Ops.int i ] in
  [
    ( "of a load of its own element",
      fun _ s -> Ops.store (at s 1) (Ops.load (at s 1) []) );
    ( "to an invalid index",
      fun _ s ->
        Ops.store (Ops.index s [ Ops.invalid ]) (Ops.int ~dtype:Int32 5) );
    ("of an invalid value", fun _ s -> Ops.store (at s 1) Ops.invalid);
    ( "to an invalid index of storage before the store",
      fun a s -> Ops.store (Ops.index a [ Ops.invalid ]) (Ops.load (at s 1) [])
    );
  ]

let stores_before =
  group "stores ordered before others"
    [
      test "a store a constant index waits on is kept" (fun () ->
          equal (array Dtypes.value)
            (int_values [ 7; 9 ])
            (stored_on_host (store_behind_constant ~loop:false)));
      test "a store a loop's constant bound waits on is kept" (fun () ->
          equal (array Dtypes.value)
            (int_values [ 7; 9 ])
            (stored_on_host (store_behind_constant ~loop:true)));
      cases "a store that folds away keeps the stores it waits on" ~id:fst
        folded_stores (fun (_, f) ->
          equal (array Dtypes.value)
            (int_values [ 7; 0; 0 ])
            (stored_on_host (folded_store f)));
    ]

(* A maximum of weak integers

   A pad's fill is a bare constant: where the value it pads folds away, a
   maximum of the padding is one of weak integers, as in rune's Fold of a padded
   window. Its identity is the least value of its accumulator's width. *)

(* The greatest over [r1 < 5] of, where [r1 < 4], the greatest of a weak [0]
   over [r0 < 2], and [0] elsewhere: [0]. *)
let weak_max_kernel () =
  let open Ops.O in
  let out = Shape.param ~shape:[ Int 1 ] 0 Int32 in
  let r1 = Ops.range ~axis_type:Weak (Int 5) [ 1 ] in
  let r0 = Ops.range ~axis_type:Weak (Int 3) [ 0 ] in
  let inner = Ops.where (r0 < int 2) (int 0) (Ops.const `Invalid) in
  let inner = Ops.reduce inner Op.Max [ r0 ] in
  let outer = Ops.reduce (Ops.where (r1 < int 4) inner (int 0)) Op.Max [ r1 ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.store (Ops.index out [ int 0 ]) (Ops.cast outer Int32) ]

let weak_max =
  group "a maximum of weak integers"
    [
      test "is the greatest value it reduces" (fun () ->
          let prg = Codegen.to_program (weak_max_kernel ()) (Lazy.force host) in
          equal (array Dtypes.value)
            [| `Int Bigint.zero |]
            (List.assoc 0 (Run.on_host prg [])));
    ]

(* Reductions of weak integers

   A weak integer is a number of no width: a running value of them takes one
   that holds each partial result, and what reads the reduction computes past
   it. *)

(* [out[i] = factor (o over r < n of x[i + r] clamped to (least, most))], of the
   terms where [x[i + r]] is below [below]. *)
let weak_reduce_kernel o ~n ~below ~least ~most ~factor =
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let r = Ops.range ~axis_type:Loop n [ 1 ] in
  let x = Ops.index (Shape.param ~shape:[ Int 12 ] 1 Int64) [ i + r ] in
  let bound z = Ops.const (`Int z) in
  let clamped = Ops.maximum (Ops.cast x Weak_int) (bound least) in
  let term = Ops.minimum clamped (bound most) in
  let term =
    match below with
    | None -> term
    | Some b -> Ops.where (x < Ops.int ~dtype:Int64 b) term Ops.invalid
  in
  let out = Ops.index (Shape.param ~shape:[ Int 4 ] 0 Int64) [ i ] in
  let value = Ops.cast (Ops.reduce term o [ r ] * int factor) Int64 in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ (Ops.store out value) [ i ] ]

(* What [k]'s program leaves in the storage of slot 0, in the evaluator, which
   refuses a store outside the bounds that its storage states. *)
let evaluated k ~vars xs =
  let sink = Codegen.full_rewrite_to_sink k (Lazy.force host) in
  let nodes = Ops.toposort ~calls:Skip sink in
  (* Registers number their slots apart from the parameters'. *)
  let apart = 100 in
  let own u =
    match (Ops.op u, Ops.arg u) with
    | (Op.Buffer | Op.Alloc), Param p ->
        let slot = p.slot + apart in
        let zeros = Array.make (Shape.max_numel u) (`Int Bigint.zero) in
        Some ((u, Ops.replace u ~arg:(Param { p with slot })), (slot, zeros))
    | _ -> None
  in
  let bound u =
    let value v = Shape.const_like u (`Int (Bigint.of_int v)) in
    if Ops.op u <> Op.Param || Ops.addrspace u <> Some Dtype.Alu then None
    else
      let name = Option.get (Ops.param_arg_of u).name in
      Some (u, value (List.assoc name vars))
  in
  let moved, registers = List.split (List.filter_map own nodes) in
  let given = [ (0, Array.make 4 (`Int Bigint.zero)); (1, xs) ] in
  Ops.substitute ~calls:Skip ~pass:Fixed_point sink
    (moved @ List.filter_map bound nodes)
  |> Interpreter.run ~buffers:(given @ registers)
  |> List.assoc 0

(* Terms between [least] and [most], such that the partial results of a sum of
   [count] of them come to the least and the greatest value of [bits] bits, but
   for [under] and [over] times [count]. *)
let clamps ~bits ~count ~under ~over =
  let edge = Bigint.shift_left Bigint.one (bits - 1) in
  let most = Bigint.floordiv edge (Bigint.of_int count) in
  ( Bigint.of_int under |> Bigint.sub (Bigint.neg most),
    Bigint.add most (Bigint.of_int over) )

let weak_reduces =
  let value v = `Int (Bigint.of_int v) in
  prop "a reduction of weak integers holds each partial result" ~count:300
    Gen.(
      quad
        (of_list ~pp:Op.pp Op.[ Add; Max ])
        (triple
           (of_list ~pp:Format.pp_print_int [ 32; 34; 64 ])
           (int_range (-1) 1) (int_range (-1) 1))
        (triple (int_range 2 9) bool (option (int_range (-2) 2)))
        (array ~size:(constant 12) (int_range (-3) 3)))
    (fun (o, (bits, under, over), (n, counted, below), xs) ->
      (* [x[j]] is the least term, the greatest one, or a small one *)
      let count = if o = Op.Max then 1 else if counted then 9 else n in
      (* A maximum past 64 bits has no machine value. *)
      let over = if o = Op.Max && bits = 64 then -1 else over in
      let under = if o = Op.Max && bits = 64 then min under 0 else under in
      let least, most = clamps ~bits ~count ~under ~over in
      let factor = if bits = 64 then 1 else 4 in
      let held = Dtype.commit_int in
      let greatest = Bigint.mul most (Bigint.of_int count)
      and smallest = Bigint.mul least (Bigint.of_int count) in
      let fits dt = Dtype.equal (held smallest greatest) dt in
      cover "an accumulator of 32 bits, to its edges"
        (fits Int32 && Array.mem 3 xs && Array.mem (-3) xs);
      cover "one past 32 bits by a unit a term" (bits = 32 && not (fits Int32));
      cover "terms left out past 32 bits" (below <> None && bits > 32);
      cover "a count known at launch" counted;
      let size : Ops.sint =
        if counted then Sym (Ops.variable "n" (value 0) (value 9)) else Int n
      in
      let k = weak_reduce_kernel o ~n:size ~below ~least ~most ~factor in
      let term = function
        | 3 -> `Int most
        | -3 -> `Int least
        | small -> value small
      in
      let xs = Array.map term xs in
      let vars = if counted then [ ("n", n) ] else [] in
      let want =
        let vars = List.map (fun (v, n) -> (v, value n)) vars in
        Interpreter.writes ~vars ~buffers:[ (1, xs) ] k
      in
      let got =
        Run.on_host ~vars (Codegen.to_program k (Lazy.force host)) [ (1, xs) ]
      in
      let ran = evaluated k ~vars xs in
      (* with no term, an element is left open *)
      let got = List.assoc 0 got in
      List.iter
        (fun (_, j, v) ->
          equal ~msg:"on the host" Dtypes.value v got.(j);
          equal ~msg:"in the evaluator" Dtypes.value v ran.(j))
        want)

(* [out[i] = y[count of the x[r] below 3 i]]: a sum that indexes storage. *)
let weak_sum_indexes =
  let value v = `Int (Bigint.of_int v) in
  prop "a sum of weak integers indexes storage" ~count:40
    Gen.(pair (int_range 1 9) (array ~size:(constant 9) (int_range (-2) 10)))
    (fun (n, xs) ->
      let open Ops.O in
      let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
      let r = Ops.range ~axis_type:Loop (Int n) [ 1 ] in
      let x = Ops.index (Shape.param ~shape:[ Int 9 ] 1 Int8) [ r ] in
      let is_below = Ops.cast x Weak_int < i * int 3 in
      let one = Ops.where is_below (int 1) (int 0) in
      let count = Ops.reduce one Op.Add [ r ] in
      let y = Shape.param ~shape:[ Int 10 ] 2 Int32 in
      let out = Ops.index (Shape.param ~shape:[ Int 4 ] 0 Int32) [ i ] in
      let k =
        Ops.sink ~kernel:(Ops.kernel_info ())
          [ Ops.end_ (Ops.store out (Ops.index y [ count ])) [ i ] ]
      in
      let below i =
        List.length
          (List.filter (fun r -> Stdlib.(xs.(r) < 3 * i)) (List.init n Fun.id))
      in
      let want = Array.init 4 (fun i -> value Stdlib.(100 + below i)) in
      let ys = Array.init 10 (fun j -> value Stdlib.(100 + j)) in
      let prg = Codegen.to_program k (Lazy.force host) in
      let got = Run.on_host prg [ (1, Array.map value xs); (2, ys) ] in
      equal (array Dtypes.value) want (List.assoc 0 got))

(* [out[i] = 4 (i s)], [i s] read from registers. *)
let weak_stage =
  test "a stage of weak integers holds them past 32 bits" (fun () ->
      let value v = `Int (Bigint.of_int v) in
      let s = Ops.variable "s" (value 1) (value (1 lsl 34)) in
      let loop id = Ops.range ~axis_type:Loop (Int 4) [ id ] in
      let i = loop 0 and r = loop 1 in
      let opts : Ops.stage_opts =
        { device = None; addrspace = Reg; keep = Whole }
      in
      let products = Ops.stage ~opts Ops.O.(r * s) [ r ] in
      let out = Ops.index (Shape.param ~shape:[ Int 4 ] 0 Int64) [ i ] in
      let read = Ops.cast Ops.O.(Ops.index products [ i ] * int 4) Int64 in
      let k =
        Ops.sink ~kernel:(Ops.kernel_info ())
          [ Ops.end_ (Ops.store out read) [ i ] ]
      in
      let prg = Codegen.to_program k (Lazy.force host) in
      List.iter
        (fun s ->
          equal (array Dtypes.value)
            (Array.init 4 (fun i -> value (4 * i * s)))
            (List.assoc 0 (Run.on_host ~vars:[ ("s", s) ] prg [])))
        [ 1; 1 lsl 29; 1 lsl 34 ])

(* Bounds under a gate

   A gate bounds the place of the access it guards, and nothing else that reads
   the same integers. *)

(* [out[i] = i s + c] and [read[i] = g ? x[i s + c] : 0], where [g] bounds the
   place by [x]'s 64 elements, by itself or by what it is computed from. *)
let shared_place_kernel ~gate ~offset ~access_first =
  let most = `Int (Bigint.of_int (1 lsl 34)) in
  let s = Ops.variable "s" (`Int Bigint.one) most in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let place = (i * s) + int offset in
  let g =
    match gate with
    | `Place -> place < int 64
    | `Factor -> (s < int 4) land (place < int 64)
    | `Trip -> (i < int 1) land (place < int 64)
  in
  let at slot dt = Ops.index (Shape.param ~shape:[ Int 8 ] slot dt) [ i ] in
  let x = Shape.param ~shape:[ Int 64 ] 1 Float32 in
  let read = Ops.where g (Ops.index x [ Shape.valid place g ]) (float 0.) in
  let stores =
    [
      Ops.store (at 0 Int64) (Ops.cast place Int64);
      Ops.store (at 2 Float32) read;
    ]
  in
  let stores = if access_first then List.rev stores else stores in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ (Ops.group stores) [ i ] ]

let shared_places =
  let value v = `Int (Bigint.of_int v) in
  let xs = Array.init 64 (fun i -> `Float (float_of_int (i + 1))) in
  let gates = [ ("place", `Place); ("factor", `Factor); ("trip", `Trip) ] in
  let pp_gate ppf (name, _) = Format.pp_print_string ppf name in
  prop "a gate bounds the place it guards for no other reader" ~count:100
    Gen.(
      quad
        (of_list ~pp:pp_gate gates)
        (of_list ~pp:Format.pp_print_int
           [ 1; 3; 9; 1 lsl 29; 1 lsl 31; 1 lsl 34 ])
        (int_range 0 9) bool)
    (fun ((_, gate), s, offset, access_first) ->
      cover "a place past 32 bits" (s >= 1 lsl 29);
      cover "places in the buffer" (s <= 3);
      let k = shared_place_kernel ~gate ~offset ~access_first in
      let want =
        Interpreter.writes ~vars:[ ("s", value s) ] ~buffers:[ (1, xs) ] k
      in
      let got =
        Run.on_host
          ~vars:[ ("s", s) ]
          (Codegen.to_program k (Lazy.force host))
          [ (1, xs) ]
      in
      List.iter
        (fun (slot, j, v) -> equal Dtypes.value v (List.assoc slot got).(j))
        want)

(* Errors *)

(* A kernel holds no conditional: only a program's instructions do. *)
let spec_breaking =
  let at = Ops.index (Shape.param ~shape:[ Int 1 ] 0 Int32) [ Ops.int 0 ] in
  let gate = Ops.lt (Ops.special (Int 4) "lidx0") (Ops.int 1) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.store at (Ops.int ~dtype:Int32 1); Ops.v If ~src:[ gate; at ] ]

let kernel_information =
  group "kernel information"
    [
      test
        "full_rewrite_to_sink raises Invalid_argument when optimising a sink \
         without kernel information" (fun () ->
          let k = Lazy.force add_kernel in
          rejects (fun () ->
              Codegen.full_rewrite_to_sink (Ops.sink (Ops.src k)) sm_89));
      test
        "to_program raises Invalid_argument on a node that is no sink or \
         program" (fun () ->
          rejects (fun () -> Codegen.to_program (Ops.int 1) sm_89));
      test
        "to_program raises Invalid_argument on a sink without kernel \
         information" (fun () ->
          let k = Lazy.force add_kernel in
          rejects (fun () -> Codegen.to_program (Ops.sink (Ops.src k)) sm_89));
    ]

let compilers =
  group "compilers"
    [
      test "a compiler that rejects the source raises Compile_error" (fun () ->
          let compiler =
            Renderer.Compiler.v (fun _ ->
                raise (Renderer.Compiler.Compile_error "no"))
          in
          raises (Renderer.Compiler.Compile_error "no") (fun () ->
              Codegen.to_program (fresh_kernel ())
                (renderer_for ~compiler sm_89_target)));
    ]

(* Diagnostics *)

let at_debug level f = Setting.context [ B (Setting.debug, level) ] f

(* tinygrad prints a tuple of optimisations: [(o,)], or [(o0, o1)]. *)
let prints_the_optimisations opts =
  let p =
    at_debug 3 (fun () ->
        Codegen.to_program (fresh_kernel ~opts_to_apply:opts ()) sm_89)
  in
  let tuple =
    match opts with
    | [ o ] -> Format.asprintf "(%a,)" Opt.pp o
    | opts ->
        "("
        ^ String.concat ", " (List.map (Format.asprintf "%a" Opt.pp) opts)
        ^ ")"
  in
  let name = Ops.function_name (kernel_info (Ops.nth p 0)) in
  contains ~sub:(Printf.sprintf "%-25s opts: %s" name tuple) (output ())

(* A child lowers the breaking graph, which must fail its check. DBGTV is read
   when the program starts, so the child runs with it set. *)
let lowers_a_breaking_graph () =
  Setting.context
    [ B (Setting.spec, 1); B (Setting.no_color, true) ]
    (fun () ->
      match
        Codegen.full_rewrite_to_sink ~optimize:false (Lazy.force marker_kernel)
          breaking
      with
      | exception Invalid_argument _ -> ()
      | _ -> failwith "the breaking graph passed its check")

let prints_a_breaking_graph () =
  match
    Disk_cache.child
      ~env:[ ("DBGTV", "1") ]
      ~cachedb:(Disk_cache.fresh ()) "breaking graph"
  with
  | Ok out -> contains ~sub:"= source arg=x" out
  | Error err -> failf "the child failed: %s" err

let prints_the_source () =
  let p = at_debug 4 (fun () -> Codegen.to_program (fresh_kernel ()) sm_89) in
  contains ~sub:(source p) (output ())

let disassembles () =
  let compiler =
    Renderer.Compiler.v
      ~disassemble:(fun _ -> print_string "<disassembled>")
      Fun.id
  in
  ignore
    (at_debug 7 (fun () ->
         Codegen.to_program (fresh_kernel ())
           (renderer_for ~compiler sm_89_target)));
  contains ~sub:"<disassembled>" (output ())

let specification =
  group "the specification"
    [
      test
        "a lowered graph that breaks the specification raises Invalid_argument"
        checks_what_it_lowers;
      test
        "with SPEC=0, a lowered graph that breaks the specification is returned"
        (fun () ->
          let lowered =
            Setting.context
              [ B (Setting.spec, 0) ]
              (fun () ->
                Codegen.full_rewrite_to_sink ~optimize:false
                  (Lazy.force marker_kernel) breaking)
          in
          mem op Source (List.map Ops.op (Ops.toposort ~calls:Enter lowered)));
      test "with SPEC=0, a kernel that breaks the specification is lowered"
        (fun () ->
          let lowered =
            Setting.context
              [ B (Setting.spec, 0) ]
              (fun () ->
                Codegen.full_rewrite_to_sink ~optimize:false spec_breaking sm_89)
          in
          mem op If (List.map Ops.op (Ops.toposort ~calls:Enter lowered)));
      test "a kernel that breaks the specification raises Invalid_argument"
        (fun () ->
          Setting.context
            [ B (Setting.spec, 1) ]
            (fun () ->
              raises_match (Exn.invalid_arg ~sub:"UOp verification failed")
                (fun () -> Codegen.full_rewrite_to_sink spec_breaking sm_89)));
      test
        "with DBGTV set, a lowered graph that breaks the specification is \
         printed"
        prints_a_breaking_graph;
    ]

let diagnostics =
  group "the setting DEBUG"
    [
      cases "DEBUG=3 prints the optimisations applied"
        ~id:(fun opts -> string_of_int (List.length opts) ^ " optimisations")
        [
          [ upcast4 ];
          [
            upcast4;
            Split { axis = 0; amount = 2; target = Upcast; top = false };
          ];
        ]
        prints_the_optimisations;
      test "DEBUG=4 prints the source" prints_the_source;
      test "DEBUG=2 prints no optimisations" (fun () ->
          ignore
            (at_debug 2 (fun () ->
                 Codegen.to_program
                   (fresh_kernel ~opts_to_apply:[ upcast4 ] ())
                   sm_89));
          not_contains ~sub:"opts:" (output ()));
      test "DEBUG=3 prints nothing of a kernel without optimisations" (fun () ->
          ignore
            (at_debug 3 (fun () ->
                 Codegen.to_program (fresh_kernel ~opts_to_apply:[] ()) sm_89));
          not_contains ~sub:"opts:" (output ()));
      test "DEBUG=7 disassembles the binary" disassembles;
      test "DEBUG=2 prints no source" (fun () ->
          let p =
            at_debug 2 (fun () -> Codegen.to_program (fresh_kernel ()) sm_89)
          in
          not_contains ~sub:(source p) (output ()));
    ]

(* Instruction lists *)

let rule pat f = Ops.Pattern_matcher.rule pat f
let matcher rules = Ops.Pattern_matcher.fold (fun () -> rules)
let nothing = matcher []
let lidx = Ops.special (Int 4) "lidx0"
let gidx = Ops.special (Int 8) "gidx0"

(* A special node becomes another; users are rebuilt on it. *)
let to_gidx =
  matcher [ rule (Ops.Upat.op Special) (fun _ -> Some (gidx, [ gidx ])) ]

let line_rewrites =
  let sum = Ops.add lidx lidx in
  group "line_rewrite"
    [
      group "a matcher that matches nothing leaves the list as it is"
        (per_row ~only:on_clang (fun row ->
             let l = Ops.src (Ops.nth (program row) 1) in
             equal (list Uops.uop) l (Codegen.line_rewrite l nothing ())));
      test "a node's users see the node its rule gives" (fun () ->
          equal (list Uops.uop)
            [ gidx; Ops.add gidx gidx ]
            (Codegen.line_rewrite [ lidx; sum ] to_gidx ()));
      test "a rule's instructions replace its node, in order" (fun () ->
          let twice =
            matcher
              [
                rule (Ops.Upat.op Add ~name:"x") (fun m ->
                    Some (m "x", [ Ops.neg (m "x"); m "x" ]));
              ]
          in
          equal (list Uops.uop)
            [ lidx; Ops.neg sum; sum ]
            (Codegen.line_rewrite [ lidx; sum ] twice ()));
      test "a rule matches the node rebuilt on its sources' results" (fun () ->
          let rebuilt =
            Ops.Pattern_matcher.append to_gidx
              (matcher
                 [
                   rule
                     (Ops.Upat.op Add
                        ~src:
                          [
                            Ops.Upat.op Special ~arg:(String "gidx0");
                            Ops.Upat.wild;
                          ]
                        ~name:"x")
                     (fun m -> Some (m "x", [ Ops.neg (m "x") ]));
                 ])
          in
          equal (list Uops.uop)
            [ gidx; Ops.neg (Ops.add gidx gidx) ]
            (Codegen.line_rewrite [ lidx; sum ] rebuilt ()));
    ]

(* A store of 1 into the int buffer of slot 0, at the thread's index. *)
let thread_out = Shape.param ~shape:[ Int 4 ] 0 Int32
let thread_cell = Ops.index thread_out [ lidx ]
let one = Ops.int ~dtype:Int32 1
let gate = Ops.ne lidx (Ops.int 0)
let store dst gate = Ops.v Store ~src:[ dst; one; gate ]
let cleaned uops = Codegen.line_rewrite uops Codegen.pm_linearize_cleanups ()

let made_conditional dst =
  let gated = store dst gate in
  let ungated = Ops.v Store ~src:[ dst; one ] in
  let if_ = Ops.v If ~src:[ gate; dst ] in
  equal (list Uops.uop)
    [ gate; dst; if_; ungated; Ops.v Endif ~src:[ if_ ] ]
    (cleaned [ gate; dst; gated ])

let pointer_cast dt = Ops.v Cast ~src:[ thread_cell ] ~arg:(Dtype dt)

let cleanups =
  group "pm_linearize_cleanups"
    [
      test "a gated store becomes a store inside an if on its gate" (fun () ->
          made_conditional thread_cell);
      test "so does a gated store through a cast of its index" (fun () ->
          made_conditional (pointer_cast Float32));
      cases "leaves alone a store it does not match" ~id:fst
        [
          ( "through a bitcast of its index",
            store (Ops.v Bitcast ~src:[ thread_cell ] ~arg:(Dtype Float32)) gate
          );
          ( "through a cast of a cast of its index",
            store
              (Ops.v Cast ~src:[ pointer_cast Float32 ] ~arg:(Dtype Int32))
              gate );
          ("gated by a value that is no boolean", store thread_cell lidx);
          ("without a gate", Ops.v Store ~src:[ thread_cell; one ]);
        ]
        (fun (_, st) -> equal (list Uops.uop) [ st ] (cleaned [ st ]));
      cases "raises Invalid_argument on an if already in the list" ~id:fst
        [
          ("if", Ops.v If ~src:[ gate; thread_cell ]);
          ("endif", Ops.v Endif ~src:[ Ops.v If ~src:[ gate; thread_cell ] ]);
        ]
        (fun (_, u) -> rejects (fun () -> cleaned [ u ]));
    ]

(* Host programs in blocks

   A host program splits into blocks, which the host's cores run at once, the
   largest weak loop that every store to memory, call and piece of custom code
   depends on. *)

let split_of prg =
  Option.map
    (fun (s : Ops.split) -> s.iterations)
    (kernel_info (Ops.nth prg 0)).split

let sint = Testable.make ~pp:Shape.Sint.pp ~equal:Shape.Sint.equal

let in_blocks uops =
  Codegen.to_program (Ops.sink ~kernel:(Ops.kernel_info ()) uops) x86

let float_param n slot = Shape.param ~shape:[ Int n ] slot Float32

let splits_the_output_loop () =
  let i = Ops.range ~axis_type:Weak (Int 1024) [ 0 ] in
  let a = Ops.index (float_param 1024 1) [ i ] in
  let prg =
    in_blocks
      [ Ops.end_ (Ops.store (Ops.index (float_param 1024 0) [ i ]) a) [ i ] ]
  in
  let names =
    match Ops.arg prg with
    | Program p -> List.map Ops.expr (scalars_of p)
    | _ -> invalid_arg "a program holds its program information"
  in
  equal (list string) [ "block_lo"; "block_hi" ] names

(* The trips of the loop that runs in blocks, of a transpose of no
   optimisation into [rows] rows of 64 consecutive floats. *)
let split_of_transpose rows =
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 64) [ 1 ] in
  let at a n b = Ops.add (Ops.mul a (Ops.int n)) b in
  let prg =
    Codegen.to_program
      (Ops.sink
         ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
         [
           Ops.end_
             (Ops.store
                (Ops.index (float_param (rows * 64) 0) [ at i 64 j ])
                (Ops.index (float_param (rows * 64) 1) [ at j rows i ]))
             [ i; j ];
         ])
      x86
  in
  match (kernel_info (Ops.nth prg 0)).split with
  | Some { iterations = Int n; _ } -> n
  | Some { iterations = Sym u; _ } -> failf "the split's iterations %a" Ops.pp u
  | None -> failf "a loop runs in blocks"

(* Over 56 rows, both loops fill a host, and blocks of the rows' loop share no
   cache line, where the 64 trips along a row give two blocks of whole lines of
   128 bytes: the rows' loop runs in blocks, though shorter. Over 8 rows, the
   rows' loop fills less of a host, and the loop along the rows runs. *)
let splits_rows_of_lines () =
  equal int 56 (split_of_transpose 56);
  equal int 64 (split_of_transpose 8)

(* [out[r, c] = a[r] * b[c]] as bytes, over 56 rows of 2048: both loops fill a
   host, and the 64 trips along a row store vectors of 32 bytes each, which give
   16 blocks of whole lines where the rows give 56. *)
let splits_rows_of_vectors () =
  let r = Ops.range ~axis_type:Weak (Int 56) [ 0 ]
  and c = Ops.range ~axis_type:Weak (Int 2048) [ 1 ] in
  let value =
    Ops.mul
      (Ops.index (float_param 56 1) [ r ])
      (Ops.index (float_param 2048 2) [ c ])
  in
  let out = Shape.param ~shape:[ Int (56 * 2048) ] 0 Uint8 in
  let at = Ops.O.((r * Ops.int 2048) + c) in
  let prg =
    in_blocks
      [
        Ops.end_
          (Ops.store (Ops.index out [ at ]) (Ops.cast value Uint8))
          [ r; c ];
      ]
  in
  equal (option sint) (Some (Int 56)) (split_of prg)

(* [out[a * 4096 + b * 64] = 1] for [a] and [b] below 64: both loops fill a
   host, and every trip of either moves the store past a line. *)
let loops_in_blocks sink =
  (* The bound of the loop that splits is the launch's. *)
  let is_block u =
    Ops.is Range u
    && Ops.op_in_backward_slice_with_self ~calls:Skip (Ops.nth u 0) [ Param ]
  in
  List.filter is_block (Ops.toposort ~calls:Skip (Blocks.split sink))
  |> List.map Ops.axis_id

let splits_the_first_of_alike_loops first =
  let loop k = Ops.range ~axis_type:Weak ~dtype:Int32 (Int 64) [ k ] in
  let a = loop first and b = loop (1 - first) in
  let out = float_param (64 * 4096) 0 in
  let n = Ops.int ~dtype:Int32 in
  let at = Ops.O.((a * n 4096) + (b * n 64)) in
  let store = Ops.store (Ops.index out [ at ]) (Ops.float 1.) in
  let kernel = Ops.kernel_info () in
  equal
    (list (list int))
    [ [ first ] ]
    (loops_in_blocks (Ops.sink ~kernel [ Ops.end_ store [ a; b ] ]))

(* [out[15 - k + row * 16] = 1] for [row] and [k] below 16, the place computed
   in [dt]: blocks of rows hold a line each, and those of [k] share them all. In
   uint8 a step of -1 is 255. With [past], the place is [k + row * 16] past a
   parameter of [dt]: a step of 1, whether or not the place wraps. The place
   reads [k] first, the loop that runs in blocks where the steps are unknown. *)
let splits_rows_at_an_index_of (dt, past) =
  let loop k = Ops.range ~axis_type:Weak ~dtype:Int32 (Int 16) [ k ] in
  let k = loop 0 and row = loop 1 in
  let at =
    if past then
      let p = Ops.variable ~dtype:dt "p" (Dtype.min dt) (Dtype.max dt) in
      Ops.O.(p + Ops.cast (k + (row * int 16)) dt)
    else Ops.cast Ops.O.(int 15 - k + (row * int 16)) dt
  in
  let store = Ops.store (Ops.index (float_param 256 0) [ at ]) (Ops.float 1.) in
  let kernel = Ops.kernel_info () in
  equal
    (list (list int))
    [ [ 1 ] ]
    (loops_in_blocks (Ops.sink ~kernel [ Ops.end_ store [ k; row ] ]))

(* A kernel whose buffers take the slots 0 and 2, and which reads a variable:
   the block's bounds take the first two slots past the buffers', and the
   variable the first past theirs, so that a launch finds each by its slot. *)
let numbers_past_a_skipped_slot () =
  let i = Ops.range ~axis_type:Weak (Int 1022) [ 0 ] in
  let n =
    Ops.variable ~dtype:Int32 "n" (Dtype.Value.of_int 0)
      (Dtype.Value.of_int 100)
  in
  let value =
    Ops.add (Ops.index (float_param 1022 2) [ i ]) (Ops.cast n Float32)
  in
  let prg =
    in_blocks
      [
        Ops.end_ (Ops.store (Ops.index (float_param 1022 0) [ i ]) value) [ i ];
      ]
  in
  let slots =
    match Ops.arg prg with
    | Program p ->
        List.map
          (fun v ->
            match Ops.arg v with
            | Ops.Param q -> (Ops.expr v, q.slot)
            | _ -> invalid_arg "a variable of a program is a parameter")
          (scalars_of p)
    | _ -> invalid_arg "a program holds its program information"
  in
  equal
    (list (pair string int))
    [ ("block_lo", 3); ("block_hi", 4); ("n", 5) ]
    slots

(* Two outputs, each written in a loop of its own: no loop is read by every
   store, and splitting either would run the other's whole loop in every
   block. *)
let leaves_separate_loops () =
  let i = Ops.range ~axis_type:Weak (Int 1024) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 512) [ 1 ] in
  let copy slot r n =
    Ops.end_
      (Ops.store
         (Ops.index (float_param n slot) [ r ])
         (Ops.index (float_param n 2) [ r ]))
      [ r ]
  in
  equal (option sint) None
    (split_of (in_blocks [ copy 0 i 1024; copy 1 j 512 ]))

let leaves_a_store_of_no_loop () =
  let i = Ops.range ~axis_type:Weak (Int 1024) [ 0 ] in
  let a = Ops.index (float_param 1024 2) [ i ] in
  equal (option sint) None
    (split_of
       (in_blocks
          [
            Ops.end_ (Ops.store (Ops.index (float_param 1024 0) [ i ]) a) [ i ];
            Ops.store (Ops.index (float_param 1 1) [ Ops.int 0 ]) (Ops.float 1.);
          ]))

(* The iterations of a loop in order may read what earlier ones wrote. *)
let leaves_a_loop_in_order () =
  let i = Ops.range ~axis_type:Loop (Int 1024) [ 0 ] in
  let a = Ops.index (float_param 1024 1) [ i ] in
  equal (option sint) None
    (split_of
       (in_blocks
          [
            Ops.end_ (Ops.store (Ops.index (float_param 1024 0) [ i ]) a) [ i ];
          ]))

(* Loops of a constant count, and of a variable's from its least to its most,
   and whether a grid can end where each does: none is empty, and an axis holds
   2^32 - 1. 4294967291 is the greatest prime below 2^32, and 4294967311 the
   least above. *)
let ended_loops =
  [
    (4_294_967_291, 4_294_967_291, true);
    (4_294_967_311, 4_294_967_311, false);
    (1, (1 lsl 32) - 1, true);
    (1, 1 lsl 32, false);
    (0, 8, false);
  ]

let splits_where_a_grid_ends (least, most, splits) =
  let count : Ops.sint =
    if least = most then Int most
    else
      Sym
        (Ops.variable ~dtype:Int64 "n" (Dtype.Value.of_int least)
           (Dtype.Value.of_int most))
  in
  let i = Ops.range ~axis_type:Weak count [ 0 ] in
  let out = Shape.param ~shape:[ Int most ] 0 Uint8 in
  let store = Ops.store (Ops.index out [ i ]) (Ops.int ~dtype:Uint8 1) in
  let kernel = Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ store [ i ] ] in
  let lowered =
    Setting.context
      [ B (Setting.noopt, true) ]
      (fun () -> Codegen.full_rewrite_to_sink kernel x86)
  in
  equal bool splits (Option.is_some (kernel_info lowered).split)

let leaves_a_reduction () =
  let j = Ops.range ~axis_type:Weak (Int 4096) [ 0 ] in
  let sum = Ops.reduce (Ops.index (float_param 4096 1) [ j ]) Op.Add [ j ] in
  equal (option sint) None
    (split_of
       (in_blocks [ Ops.store (Ops.index (float_param 1 0) [ Ops.int 0 ]) sum ]))

(* A store of a value valid where r < 4 shrinks its loop to 4 iterations and
   drops the guard; the split keeps both. *)
let keeps_a_shrunk_loop () =
  let r = Ops.range ~axis_type:Weak (Int 204) [ 0 ] in
  let x = Ops.where (Ops.lt r (Ops.int 4)) (Ops.float 1.) Ops.invalid in
  let prg =
    Setting.context
      [ B (Setting.noopt, true) ]
      (fun () ->
        in_blocks
          [ Ops.end_ (Ops.store (Ops.index (float_param 204 0) [ r ]) x) [ r ] ])
  in
  equal (option sint) (Some (Int 4)) (split_of prg);
  equal int ~msg:"selections" 0 (count Where (Ops.src (Ops.nth prg 1)))

(* [out[p[i]] = max(not (i / 100), y[i])] over 67 elements: in instructions, a
   block of eight vectors of 8 lanes and one of the 3 elements left over, whose
   positions are read after the vectors. Past the first block [y] holds no
   vector. *)
let splits_a_store_at_read_positions () =
  let n = 67 in
  let ints f = Array.init n (fun i -> `Int (Bigint.of_int (f i))) in
  let param slot dt = Shape.param ~shape:[ Int n ] slot dt in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let at slot dt = Ops.index (param slot dt) [ i ] in
  let hundred = Ops.int ~dtype:Uint64 100 in
  let quotient = Ops.alu (Ops.cast i Uint64) Truncdiv [ hundred ] in
  let greatest = Ops.const ~dtype:Uint64 (Dtype.max Uint64 :> Dtype.const) in
  let value = Ops.alu (Ops.alu quotient Xor [ greatest ]) Max [ at 2 Uint64 ] in
  let place = Ops.load (at 1 Int64) [] in
  let k =
    Ops.sink ~kernel:(Ops.kernel_info ())
      [
        Ops.end_ (Ops.store (Ops.index (param 0 Uint64) [ place ]) value) [ i ];
      ]
  in
  let buffers = [ (1, ints (fun i -> i * 2 mod n)); (2, ints Fun.id) ] in
  let prg = Codegen.to_program k (Run.instructions ()) in
  equal (array Dtypes.value)
    (Array.make n (Dtype.max Uint64))
    (List.assoc 0 (Run.on_host prg buffers))

(* An index of a buffer of 2^25 elements, past the 2^31 / 127 a block count of
   up to 127 would multiply, stays 32 bits wide. *)
let keeps_narrow_indices () =
  let n = 1 lsl 25 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let a = Ops.index (float_param n 1) [ i ] in
  let store = Ops.store (Ops.index (float_param n 0) [ i ]) a in
  let kernel = Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ store [ i ] ] in
  let lowered = Codegen.full_rewrite_to_sink kernel x86 in
  is_some ~msg:"the program is split" (kernel_info lowered).split;
  let arithmetic = alu (Ops.toposort ~calls:Enter lowered) in
  greater ~msg:"operations" int ~than:0 (List.length arithmetic);
  equal (list Uops.uop) [] (List.filter wide arithmetic)

(* 2^16 sums of 2^16 products count at least a product and a sum each, 2^33
   operations: past the 32-bit index type a block's count is kept in. *)
let counts_a_large_loop () =
  let n = 1 lsl 16 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
  let x =
    Ops.mul
      (Ops.index (float_param n 1) [ i ])
      (Ops.index (float_param n 2) [ j ])
  in
  let sum = Ops.reduce x Op.Add [ j ] in
  let prg =
    in_blocks
      [ Ops.end_ (Ops.store (Ops.index (float_param n 0) [ i ]) sum) [ i ] ]
  in
  match (kernel_info (Ops.nth prg 0)).estimates with
  | Some { ops = Int ops; _ } -> at_least int ~than:(1 lsl 33) ops
  | Some { ops = Sym u; _ } -> failf "the operations count %a" Ops.pp u
  | None -> failf "a program has estimates"

(* A loop as long as a loaded int64 says counts its greatest, 2^63 - 1 trips of
   at least a product and a sum, in each of the 64 rows that split: past an
   int64, where a wrapped count is negative and the kernel looks idle. *)
let counts_loaded_trips () =
  let i = Ops.range ~axis_type:Weak (Int 64) [ 0 ] in
  let trips = Ops.index (Shape.param ~shape:[ Int 64 ] 1 Int64) [ i ] in
  let j = Ops.range ~axis_type:Loop (Sym trips) [ 1 ] in
  let x = Ops.cast j Float32 in
  let sum = Ops.reduce Ops.O.(x * x) Op.Add [ j ] in
  let prg =
    in_blocks
      [ Ops.end_ (Ops.store (Ops.index (float_param 64 0) [ i ]) sum) [ i ] ]
  in
  match (kernel_info (Ops.nth prg 0)).estimates with
  | Some { ops; _ } ->
      let ops = Shape.sym_compile_z ops (fun _ () -> 0) () in
      let least = Bigint.(mul (of_int 128) (of_int64 Int64.max_int)) in
      at_least (Testable.with_compare Bigint.compare Dtypes.z) ~than:least ops
  | None -> failf "a program has estimates"

(* Loops bounded by memory

   A loop's trips may be what memory holds, as [j < x[0]], read through an
   explicit load or, as a front end writes it, a bare index. A launch computes
   its counts of threads before the kernel runs, so such a loop stays a loop of
   the kernel. *)

let bounded_by_memory read =
  let x = Shape.param ~shape:[ Int 1 ] 1 Uint8 in
  let at = Ops.index x [ Ops.int 0 ] in
  let at = match read with `Load -> Ops.load at [] | `Index -> at in
  let j =
    Ops.range ~axis_type:Weak ~dtype:Int32 (Sym (Ops.cast at Int32)) [ 0 ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store (Ops.index (float_param 255 0) [ j ]) (Ops.float 1.))
        [ j ];
    ]

let memory_bounds =
  cases "a loop whose bound reads memory stays a loop of a kernel on threads"
    ~id:(function `Load -> "load" | `Index -> "index")
    [ `Load; `Index ]
    (fun read ->
      let lowered =
        Codegen.full_rewrite_to_sink (bounded_by_memory read) sm_89
      in
      let uops = Ops.toposort ~calls:Enter lowered in
      equal int ~msg:"threads" 0 (count Special uops);
      equal int ~msg:"loops" 1 (count Range uops))

(* [out[i] = sum of x[4 r + i]] over the rows [r < n] whose element lies among
   the first 10 of [x]. [n] is [counts[0] + counts[1]] where [counts[0]] is not
   0, else 0: its selections ask one condition twice, and read memory. *)
let gated_by_loaded_rows =
  let count k =
    let counts = Shape.param ~shape:[ Int 2 ] 1 Uint8 in
    Ops.cast (Ops.load (Ops.index counts [ Ops.int k ]) []) Int32
  in
  let some = Ops.lt (Ops.int ~dtype:Int32 0) (count 0) in
  let other = Ops.where some (count 1) (count 0) in
  let n = Ops.where some (Ops.add (count 0) other) (Ops.int ~dtype:Int32 0) in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let r = Ops.range ~axis_type:Loop ~dtype:Int32 (Sym n) [ 1 ] in
  let at = Ops.O.((Ops.cast r Weak_int * int 4) + i) in
  let inside = Shape.valid at Ops.O.(at < int 10) in
  let term =
    Ops.where
      Ops.O.(at < int 10)
      (Ops.load (Ops.index (float_param 16 2) [ inside ]) [])
      (Ops.float ~dtype:Float32 0.)
  in
  let sum = Ops.reduce term Op.Add [ r ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"loaded_rows" ~opts_to_apply:[] ())
    [ Ops.end_ (Ops.store (Ops.index (float_param 4 0) [ i ]) sum) [ i ] ]

let loaded_bounds_stay_one =
  let expected (n0, n1) =
    let n = if n0 = 0 then 0 else n0 + n1 in
    let element i r =
      if (4 * r) + i < 10 then float_of_int ((4 * r) + i) else 0.
    in
    Array.init 4 (fun i -> List.fold_left ( +. ) 0. (List.init n (element i)))
  in
  group "a loop whose loaded bound selects twice by one condition"
    [
      cases "stays one loop, for" ~id:fst
        [
          ("the host", host_renderer);
          ("CUDA", fun () -> sm_89);
          ("HIP", fun () -> renderer_for (target "AMD" "HIP" "gfx1100"));
        ]
        (fun (_, ren) ->
          let sink =
            Codegen.full_rewrite_to_sink gated_by_loaded_rows (ren ())
          in
          let loops = List.filter (is Range) (Ops.toposort ~calls:Skip sink) in
          let ids = List.map Ops.axis_id loops in
          equal
            (list (list int))
            (List.sort_uniq compare ids)
            (List.sort compare ids));
      cases "sums the rows its counts say, on the host,"
        ~id:(fun (n0, n1) -> Printf.sprintf "%d and %d" n0 n1)
        [ (0, 3); (1, 0); (1, 1); (2, 2) ]
        (fun (n0, n1) ->
          let counts = ints [| n0; n1 |] in
          let x = floats (Array.init 16 float_of_int) in
          let prg = Codegen.to_program gated_by_loaded_rows (Lazy.force host) in
          equal (array Dtypes.value)
            (floats (expected (n0, n1)))
            (List.assoc 0 (Run.on_host prg [ (1, counts); (2, x) ])));
    ]

let blocks =
  group "host programs in blocks"
    [
      test "a host program splits the loop each store's address reads"
        splits_the_output_loop;
      test "of loops each store's address reads that fill a host, the one of \
            most blocks of whole lines splits"
        splits_rows_of_lines;
      test "a loop of vector stores counts the bytes they move at a trip"
        splits_rows_of_vectors;
      cases "of loops alike in all of it, the first splits"
        ~id:(Printf.sprintf "loop %d") [ 0; 1 ] splits_the_first_of_alike_loops;
      cases "a store moves by the signed step of its index, whatever its type"
        ~id:(fun (dt, past) ->
          Dtype.name dt ^ if past then ", past a parameter" else ", going down")
        [
          (Uint8, false);
          (Int16, false);
          (Uint16, false);
          (Int32, false);
          (Uint32, false);
          (Uint8, true);
          (Int32, true);
        ]
        splits_rows_at_an_index_of;
      test "stores of separate loops split none" leaves_separate_loops;
      test "a store of no loop splits none" leaves_a_store_of_no_loop;
      test "a reduction's loop is never split" leaves_a_reduction;
      test "a loop in order is never split" leaves_a_loop_in_order;
      cases "a loop splits where a grid can end where it does"
        ~id:(fun (least, most, _) -> Printf.sprintf "%d to %d" least most)
        ended_loops splits_where_a_grid_ends;
      test "a loop shrunk by its guard splits at its shrunk end, unguarded"
        keeps_a_shrunk_loop;
      test "a loop of vectors that stores at positions it reads splits"
        splits_a_store_at_read_positions;
      test "a split loop of 2^25 iterations keeps 32-bit indices"
        keeps_narrow_indices;
      test "a split loop's estimates count its whole loop past 2^31"
        counts_a_large_loop;
      test "a split loop's estimates count a loop of loaded int64 trips"
        counts_loaded_trips;
      test
        "a split's bounds and a variable take slots of their own past buffers \
         that skip one"
        numbers_past_a_skipped_slot;
    ]

(* Launches

   A launch's members compile to one program, which states their work: the sum
   of each member's estimates, as its own program states them, so that a
   profile's line for the launch gives its throughput. *)

(* [out[i] = a[i] * 2 + 1] over 4096 floats and [out[i] = a[i] * a[i]] over
   2048, called on buffers of [device]: members a GPU's launch joins, which
   holds no member that reduces beside another kernel's. *)
let launch_members device =
  let buf n = Ops.new_buffer device n Float32 in
  let a = buf 4096 in
  let i = Ops.range ~axis_type:Weak (Int 4096) [ 0 ] in
  let scaled =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"scaled" ())
      [
        Ops.end_
          (Ops.store
             (Ops.index (float_param 4096 0) [ i ])
             Ops.O.(
               (Ops.index (float_param 4096 1) [ i ] * float 2.) + float 1.))
          [ i ];
      ]
  in
  let k = Ops.range ~axis_type:Weak (Int 2048) [ 0 ] in
  let squared =
    let x = Ops.index (float_param 4096 1) [ k ] in
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"squared" ())
      [
        Ops.end_
          (Ops.store (Ops.index (float_param 2048 0) [ k ]) Ops.O.(x * x))
          [ k ];
      ]
  in
  [ Ops.call scaled [ buf 4096; a ]; Ops.call squared [ buf 2048; a ] ]

let lowered_estimates ren sink =
  match (kernel_info (Ops.nth (Codegen.linearize sink ren) 0)).estimates with
  | Some e -> Format.asprintf "%a" Ops.pp_estimates e
  | None -> "no estimates"

let launch_estimates (device, ren) =
  let ren = Lazy.force ren in
  let calls = launch_members device in
  let members =
    List.map
      (fun c ->
        match
          (kernel_info (Ops.nth (Codegen.linearize (Ops.body c) ren) 0))
            .estimates
        with
        | Some e -> e
        | None -> failf "a member of no estimates")
      calls
  in
  let both (e0 : Ops.estimates) (e1 : Ops.estimates) : Ops.estimates =
    Shape.Sint.
      { ops = e0.ops + e1.ops; lds = e0.lds + e1.lds; mem = e0.mem + e1.mem }
  in
  equal string
    (Format.asprintf "%a" Ops.pp_estimates
       (List.fold_left both Renderer.Estimates.zero members))
    (lowered_estimates ren (Ops.body (Shape.launch calls)))

(* [out[i] = sum_j a[i, j]] over 128 rows of 8192, and [out[i] = sum_j j^2] over
   64 rows of as many trips as [x[i]] says, whose estimate counts the greatest
   int64: members of few heavy iterations. *)
let heavy_members () =
  let buf n dt = Ops.new_buffer "CPU" n dt in
  let kernel name rows body =
    let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
    let sum = Ops.store (Ops.index (float_param rows 0) [ i ]) (body i) in
    Ops.sink ~kernel:(Ops.kernel_info ~name ()) [ Ops.end_ sum [ i ] ]
  in
  let of_rows i =
    let j = Ops.range ~axis_type:Weak (Int 8192) [ 1 ] in
    let a = float_param (128 * 8192) 1 in
    Ops.reduce (Ops.index a [ Ops.O.((i * int 8192) + j) ]) Op.Add [ j ]
  in
  let of_trips i =
    let x = Shape.param ~shape:[ Int 64 ] 1 Int64 in
    let j = Ops.range ~axis_type:Loop (Sym (Ops.index x [ i ])) [ 1 ] in
    let jf = Ops.cast j Float32 in
    Ops.reduce Ops.O.(jf * jf) Op.Add [ j ]
  in
  [
    Ops.call
      (kernel "rows" 128 of_rows)
      [ buf 128 Dtype.Float32; buf (128 * 8192) Float32 ];
    Ops.call (kernel "trips" 64 of_trips) [ buf 64 Float32; buf 64 Int64 ];
  ]

(* A host launch runs a block for each [Blocks.block_work] operations of its
   members' iterations, an iteration's at most a block's: no more blocks than
   iterations that fill one, whatever a loaded count says. *)
let launch_blocks () =
  let ren = Lazy.force host_uncompiled in
  let kernel body = kernel_info (Ops.nth (Codegen.linearize body ren) 0) in
  let trips (k : Ops.kernel_info) =
    match k.split with
    | Some { iterations = Int n; _ } -> n
    | _ -> failf "%s has no split of a constant size" k.name
  in
  let blocks calls = trips (kernel (Ops.body (Shape.launch calls))) in
  let light = launch_members "CPU" and heavy = heavy_members () in
  let operations c =
    let k = kernel (Ops.body c) in
    let n = trips k in
    let work =
      match k.estimates with
      | Some { ops = Int ops; mem = Int bytes; _ } -> Blocks.work ~ops ~bytes
      | Some _ -> max_int
      | None -> failf "a member of no estimates"
    in
    n * Int.max 1 (Int.min Blocks.block_work (work / n))
  in
  let all = light @ heavy in
  let total = List.fold_left ( + ) 0 (List.map operations all) in
  equal int ~msg:"members of little work" 1 (blocks light);
  equal int ~msg:"a loop of loaded trips" 64 (blocks [ List.nth heavy 1 ]);
  equal int ~msg:"together" (total / Blocks.block_work) (blocks all)

(* [out[i] = a[i] * 2] over [i < n], [n] a variable up to 4096, beside [out[k] =
   a[k] * a[k]] over 2048: a member whose launch dimension on a GPU, and split
   on the host, is the variable. *)
let symbolic_members device =
  let buf n = Ops.new_buffer device n Float32 in
  let a = buf 4096 in
  let n =
    Ops.variable ~dtype:Int32 "n" (Dtype.Value.of_int 1)
      (Dtype.Value.of_int 4096)
  in
  let i = Ops.range ~axis_type:Weak (Sym n) [ 0 ] in
  let scaled =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"scaled" ())
      [
        Ops.end_
          (Ops.store
             (Ops.index (float_param 4096 0) [ i ])
             Ops.O.(Ops.index (float_param 4096 1) [ i ] * float 2.))
          [ i ];
      ]
  in
  let k = Ops.range ~axis_type:Weak (Int 2048) [ 0 ] in
  let squared =
    let x = Ops.index (float_param 4096 1) [ k ] in
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"squared" ())
      [
        Ops.end_
          (Ops.store (Ops.index (float_param 2048 0) [ k ]) Ops.O.(x * x))
          [ k ];
      ]
  in
  [ Ops.call scaled [ buf 4096; a ]; Ops.call squared [ buf 2048; a ] ]

let launches =
  let targets = [ ("CUDA", lazy sm_89); ("CPU", host_uncompiled) ] in
  group "launches"
    [
      cases "a launch's estimates are its members' summed" ~id:fst targets
        launch_estimates;
      test "a host launch splits into blocks of its members' operations"
        launch_blocks;
      cases "a member of a symbolic launch dimension or split is refused"
        ~id:fst targets (fun (device, ren) ->
          let launch = Ops.body (Shape.launch (symbolic_members device)) in
          raises_match (Exn.invalid_arg ~sub:"a launch's member has a symbolic")
            (fun () -> Codegen.to_program launch (Lazy.force ren)));
    ]

(* Calls in a kernel

   A call of an external function calls the symbol the program is linked
   against. A call of a sink runs its body as a function of the kernel's
   program, whose parameters, by slot, are the call's arguments. The kernels are
   written as a front end writes them, a body's parameters taking their
   argument's address space and one element for an index. *)

let int_param ?(addrspace = Dtype.Global) ?volatile ~name slot n =
  Shape.param ~shape:[ Int n ] ~name ~addrspace ?volatile slot Int32

let loop n axis = Ops.range ~axis_type:Loop ~dtype:Int32 (Int n) [ axis ]
let element u i = Ops.index u [ i ]
let first_cell u = element u (Ops.int 0)
let i32 n = Ops.int ~dtype:Int32 n

(* [named name body] is [body] named [name], the name of the function a call of
   it in a kernel defines. *)
let named name body =
  Ops.replace body ~arg:(Kernel (Ops.kernel_info ~name ~kernel:false ()))

let named_kernel name l =
  Ops.sink ~kernel:(Ops.kernel_info ~name ~opts_to_apply:[] ()) l

(* [out[i] = a[i] + 1] over [n] elements, [out] in [addrspace]. *)
let incr ?(addrspace = Dtype.Global) n =
  let out = int_param ~addrspace ~name:"out" 0 n
  and a = int_param ~name:"A" 1 n in
  let i = loop n 0 in
  Ops.sink
    [ Ops.end_ (Ops.store (element out i) Ops.O.(element a i + i32 1)) [ i ] ]

(* [c[i] = (a[i] + 1)^2 + 10]: the kernel calls [square], which calls [incr]
   twice into registers, the second after the first. *)
let nested_calls () =
  let n = 4 in
  let square =
    let out = int_param ~addrspace:Reg ~name:"out" 0 n
    and a = int_param ~name:"A" 1 n in
    let tmp0 = Shape.alloc_like ~addrspace:Reg a
    and tmp1 = Shape.alloc_like ~addrspace:Reg a in
    let call0 = Ops.call (named "incr" (incr ~addrspace:Reg n)) [ tmp0; a ] in
    let call1 =
      Ops.call
        (named "incr" (incr ~addrspace:Reg n))
        [ tmp1; Ops.after a [ call0 ] ]
    in
    let i = loop n 1 in
    let v = element (Ops.after tmp1 [ call1 ]) i in
    Ops.sink [ Ops.end_ (Ops.store (element out i) Ops.O.(v * v)) [ i ] ]
  in
  let c = int_param ~name:"C" 0 n and a = int_param ~name:"A" 1 n in
  let tmp = Shape.alloc_like ~addrspace:Reg a in
  let call = Ops.call (named "square" square) [ tmp; a ] in
  let i = loop n 2 in
  named_kernel "nested_calls"
    [
      Ops.end_
        (Ops.store (element c i)
           Ops.O.(element (Ops.after tmp [ call ]) i + i32 10))
        [ i ];
    ]

(* [c[i] = a[i] * 3], each element by a call of [mul] on one element of each. *)
let call_loop () =
  let mul =
    let p = int_param ~name:"p" 0 1 and q = int_param ~name:"q" 1 1 in
    Ops.sink [ Ops.store (first_cell p) Ops.O.(first_cell q * i32 3) ]
  in
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 4 in
  let i = loop 4 0 in
  named_kernel "call_loop_mini"
    [ Ops.end_ (Ops.call (named "mul" mul) [ element c i; element a i ]) [ i ] ]

(* [C[i] = A[i] * 3 + i] over 16 elements, each by a call of [mul_add] on one
   element of each and the index, in a kernel the heuristic optimises. *)
let call_optimised () =
  let mul_add =
    let p = int_param ~name:"p" 0 1 and q = int_param ~name:"q" 1 1 in
    let v = Shape.param ~addrspace:Alu 2 Int32 in
    Ops.sink [ Ops.store (first_cell p) Ops.O.((first_cell q * i32 3) + v) ]
  in
  let c = int_param ~name:"C" 0 16 and a = int_param ~name:"A" 1 16 in
  let i = Ops.range ~axis_type:Weak (Int 16) [ 0 ] in
  let call =
    Ops.call (named "mul_add" mul_add)
      [ element c i; element a i; Ops.cast i Int32 ]
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"call_optimised" ())
    [ Ops.end_ call [ i ] ]

(* [C[i] = A[i] + i]: the loop's index passed to the body as a scalar. *)
let call_scalar () =
  let add =
    let out = int_param ~name:"out" 0 1 and src = int_param ~name:"src" 1 1 in
    let v = Shape.param ~addrspace:Alu 2 Int32 in
    Ops.sink [ Ops.store (first_cell out) Ops.O.(first_cell src + v) ]
  in
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 4 in
  let i = loop 4 0 in
  let call =
    Ops.call (named "add" add) [ element c i; element a i; Ops.cast i Int32 ]
  in
  named_kernel "call_scalar_arg" [ Ops.end_ call [ i ] ]

let call_unordered () =
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 4 in
  let i = loop 4 0 in
  let body = named "unordered" unordered in
  let call = Ops.call body [ element c i; element a i ] in
  named_kernel "call_unordered" [ Ops.end_ call [ i ] ]

(* [call_loop] with the body a program, linearized for the host. *)
let program_call ?precompile body =
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 4 in
  let i = loop 4 0 in
  named_kernel "call_program"
    [
      Ops.end_
        (Ops.call ?precompile (named "mul" body) [ element c i; element a i ])
        [ i ];
    ]

let mul_kernel () =
  let p = int_param ~name:"p" 0 1 and q = int_param ~name:"q" 1 1 in
  named_kernel "mul" [ Ops.store (first_cell p) Ops.O.(first_cell q * i32 3) ]

(* [k] linearized for the host as a body that another kernel calls: it takes its
   arguments as parameters, and is not optimised again. *)
let linearized_body k =
  let info =
    match Ops.arg k with Kernel info -> info | _ -> failwith "not a kernel"
  in
  let arg = Ops.Kernel { info with kernel = false; optimized = true } in
  Codegen.linearize (Ops.replace k ~arg) (Lazy.force host_clang)

(* [p[0] = q[0] * 3] where [q[0] < 3], and [p[0] = sum_k (q[0] ^ k)] there over
   100 terms, a loop that a branch skips. *)
let gated_bodies =
  let p = int_param ~name:"p" 0 1
  and q = first_cell (int_param ~name:"q" 1 1) in
  let at = element p (Shape.valid (Ops.int 0) Ops.O.(q < i32 3)) in
  let k = loop 100 0 in
  let sum = Ops.reduce (Ops.alu q Op.Xor [ Ops.cast k Int32 ]) Add [ k ] in
  let xored q =
    List.fold_left (fun n k -> n + (q lxor k)) 0 (List.init 100 Fun.id)
  in
  [
    ("alone", named_kernel "mul" [ Ops.store at Ops.O.(q * i32 3) ], [ 3; 6 ]);
    ( "in a branch",
      named_kernel "mul" [ Ops.store at sum ],
      [ xored 1; xored 2 ] );
  ]

(* [out[idx[0]] = 7] where [idx[0]] is in bounds, called on a register that
   holds zeros; then [c[j] = tmp[j] + 1]. *)
let gated_call () =
  let n = 4 in
  let gated_store =
    let out = int_param ~addrspace:Reg ~name:"out" 0 n
    and idx = int_param ~name:"idx" 1 1 in
    let i = first_cell idx in
    let valid = Ops.O.(i >= i32 0 land (i < i32 n)) in
    Ops.sink [ Ops.store (element out (Shape.valid i valid)) (i32 7) ]
  in
  let c = int_param ~name:"C" 0 n and a = int_param ~name:"A" 1 1 in
  let tmp = Shape.alloc_like ~addrspace:Reg c in
  let i = loop n 0 in
  let init = Ops.end_ (Ops.store (element tmp i) (i32 0)) [ i ] in
  let call =
    Ops.call (named "gated_store" gated_store) [ Ops.after tmp [ init ]; a ]
  in
  let j = loop n 1 in
  named_kernel "call_with_gated_store"
    [
      Ops.end_
        (Ops.store (element c j)
           Ops.O.(element (Ops.after tmp [ call ]) j + i32 1))
        [ j ];
    ]

(* [out[i] += x[i] * k]: [k] is a constant of the body, so two calls with two
   constants call two bodies of one name. *)
let axpy k =
  let out = int_param ~name:"out" 0 4 and x = int_param ~name:"x" 1 4 in
  let i = loop 4 0 in
  Ops.sink
    [
      Ops.end_
        (Ops.store (element out i)
           Ops.O.(element out i + (element x i * i32 k)))
        [ i ];
    ]

let two_bodies () =
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 4 in
  let c2 = Ops.after c [ Ops.call (named "axpy" (axpy 2)) [ c; a ] ] in
  let c3 = Ops.after c [ Ops.call (named "axpy" (axpy 3)) [ c2; a ] ] in
  let i = loop 4 1 in
  named_kernel "uopfunc"
    [ Ops.end_ (Ops.store (element c3 i) Ops.O.(element c3 i + i32 1)) [ i ] ]

(* [c = a * 3] by a call of [mul], then [c[m] = a[m]] for [m < 3], then [c[i] =
   a[i] + 1]. The body's loop is the node of the kernel's last loop, one range
   of size 4 and identity 0, which the kernel's loops must not take for
   theirs. *)
let call_body_range () =
  let mul =
    let out = int_param ~name:"out" 0 4 and a = int_param ~name:"A" 1 4 in
    let k = loop 4 0 in
    Ops.sink
      [ Ops.end_ (Ops.store (element out k) Ops.O.(element a k * i32 3)) [ k ] ]
  in
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 4 in
  let m = loop 3 1 and i = loop 4 0 in
  let call = Ops.call (named "mul" mul) [ c; a ] in
  let end_m =
    Ops.end_ (Ops.store (element (Ops.after c [ call ]) m) (element a m)) [ m ]
  in
  named_kernel "call_body_range"
    [
      Ops.end_
        (Ops.store
           (element (Ops.after c [ end_m ]) i)
           Ops.O.(element a i + i32 1))
        [ i ];
    ]

(* [c[0] = a[0] + a[0]] by a call of a body of three parameters, then [c[1] =
   c[0] + n]. *)
let call_then_variable () =
  let add =
    let out = int_param ~name:"out" 0 1
    and x = int_param ~name:"x" 1 1
    and y = int_param ~name:"y" 2 1 in
    Ops.sink [ Ops.store (first_cell out) Ops.O.(first_cell x + first_cell y) ]
  in
  let c = int_param ~name:"C" 0 2 and a = int_param ~name:"A" 1 1 in
  let n =
    Ops.variable ~dtype:Int32 "n" (Dtype.Value.of_int 0) (Dtype.Value.of_int 9)
  in
  let call =
    Ops.call (named "add" add) [ first_cell c; first_cell a; first_cell a ]
  in
  named_kernel "call_then_variable"
    [
      Ops.store
        (element c (Ops.int 1))
        Ops.O.(first_cell (Ops.after c [ call ]) + n);
    ]

(* [c[0] = a[0] + 1] by a call of a body that computes in a register of slot 9,
   then [c[1]] the sum of [a], which the kernel accumulates in a register of its
   own. *)
let call_then_sum () =
  let incr =
    let out = int_param ~name:"out" 0 1 and x = int_param ~name:"x" 1 1 in
    let tmp = Shape.alloc ~slot:9 ~addrspace:Reg [ Int 1 ] Int32 in
    let tmp =
      Ops.after tmp [ Ops.store (first_cell tmp) Ops.O.(first_cell x + i32 1) ]
    in
    Ops.sink [ Ops.store (first_cell out) (first_cell tmp) ]
  in
  let c = int_param ~name:"C" 0 2 and a = int_param ~name:"A" 1 4 in
  let call = Ops.call (named "incr" incr) [ first_cell c; first_cell a ] in
  let r = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  named_kernel "call_then_sum"
    [
      call;
      Ops.store (element c (Ops.int 1)) (Ops.reduce (element a r) Op.Add [ r ]);
    ]

(* A body's volatile parameter stays volatile in its function. *)
let volatile_call () =
  let fence =
    let p = int_param ~volatile:true ~name:"p" 0 1 in
    Ops.sink [ Ops.store (first_cell p) (i32 1) ]
  in
  let c = int_param ~volatile:true ~name:"C" 0 1 in
  named_kernel "volatile_call"
    [ Ops.call (named "fence" fence) [ first_cell c ] ]

(* [p[0] = q[0] + 1], [p] in local memory. *)
let put =
  let p = int_param ~addrspace:Local ~name:"p" 0 1
  and q = int_param ~name:"q" 1 1 in
  Ops.sink [ Ops.store (first_cell p) Ops.O.(first_cell q + i32 1) ]

let threads = 64

(* [c[t * 64 + l] = a[t * 64 + 63 - l] + 1] over 64 threads [l], for each of
   [trips] trips [t] of a loop: each thread's call of [put] writes [a[t * 64 +
   l] + 1] into its element of a local buffer, which a thread of another warp
   reads back. *)
let local_call ~trips () =
  let n = threads in
  let l = Ops.range ~axis_type:Local ~dtype:Int32 (Int n) [ 0 ] in
  let t = loop trips 1 in
  let shared = Shape.alloc ~slot:10 ~addrspace:Local [ Int n ] Int32 in
  let c = int_param ~name:"C" 0 (trips * n)
  and a = int_param ~name:"A" 1 (trips * n) in
  let row = Ops.O.(t * i32 n) and last = i32 (n - 1) in
  let shared = if trips > 1 then Ops.after shared [ t ] else shared in
  let call =
    Ops.call (named "put" put) [ element shared l; element a Ops.O.(row + l) ]
  in
  let back = element (Ops.after shared [ call ]) Ops.O.(last - l) in
  let st = Ops.store (element c Ops.O.(row + l)) back in
  named_kernel "local_call" [ Ops.end_ (Ops.end_ st [ t ]) [ l ] ]

(* [p[0] = q[0]], [q] in local memory. *)
let get =
  let p = int_param ~name:"p" 0 1
  and q = int_param ~addrspace:Local ~name:"q" 1 1 in
  Ops.sink [ Ops.store (first_cell p) (first_cell q) ]

(* [local_call]'s values, the other way round: each trip stores [a[t * 64 + l] +
   1] into its thread's element of a local buffer, and each thread's call of
   [get] reads back another warp's. *)
let local_get ~trips () =
  let n = threads in
  let l = Ops.range ~axis_type:Local ~dtype:Int32 (Int n) [ 0 ] in
  let t = loop trips 1 in
  let shared = Shape.alloc ~slot:10 ~addrspace:Local [ Int n ] Int32 in
  let c = int_param ~name:"C" 0 (trips * n)
  and a = int_param ~name:"A" 1 (trips * n) in
  let row = Ops.O.(t * i32 n) and last = i32 (n - 1) in
  let shared = Ops.after shared [ t ] in
  let put = Ops.store (element shared l) Ops.O.(element a (row + l) + i32 1) in
  let back = element (Ops.after shared [ put ]) Ops.O.(last - l) in
  let call = Ops.call (named "get" get) [ element c Ops.O.(row + l); back ] in
  named_kernel "local_get" [ Ops.end_ (Ops.end_ call [ t ]) [ l ] ]

(* A barrier lies between the first of [instructions] that is [x] and the first
   that is [y]. *)
let barrier_between instructions x y =
  let at f = Option.get (List.find_index f instructions) in
  let call = at x and read = at y in
  let barriers =
    List.filteri (fun i u -> i > call && i < read && is Barrier u) instructions
  in
  at_least int ~msg:"barriers between the call and the read" ~than:1
    (List.length barriers)

(* The node that ends the loop of [k] lowered for HIP: its body, which a barrier
   ends where the loop reads local memory it writes. *)
let loop_body k =
  let hip = renderer_for (target "AMD" "HIP" "gfx1100") in
  let lin = Codegen.linearize k hip in
  let ends = List.filter (is End) (Ops.toposort ~calls:Skip (Ops.nth lin 0)) in
  let loop_end =
    List.find
      (fun e ->
        List.exists (fun r -> Ops.axis_type r = Loop) (Ops.ended_ranges e))
      ends
  in
  Ops.op (Ops.nth loop_end 0)

let reads_local u = is Load u && in_space Local (Ops.nth u 0)

(* [frexp] writes the exponent of 8, 4, through its pointer into [c[0]]; then
   [c[1] = c[0] + 1]. *)
let call_out () =
  let c = int_param ~name:"C" 0 2 in
  let frexp = Ops.native ~returns:(Ops.Scalar Float64) (Ops.Symbol "frexp") in
  let call = Ops.call frexp [ Ops.float ~dtype:Float64 8.; first_cell c ] in
  let c = Ops.after c [ call ] in
  named_kernel "call_out"
    [ Ops.store (element c (Ops.int 1)) Ops.O.(first_cell c + i32 1) ]

(* [c[0] = int (sqrt 16) * 2]. *)
let call_ret () =
  let c = int_param ~name:"C" 0 1 in
  let sqrt = Ops.native ~returns:(Ops.Scalar Float64) (Ops.Symbol "sqrt") in
  let v = Ops.call sqrt [ Ops.float ~dtype:Float64 16. ] in
  named_kernel "call_ret"
    [ Ops.store (first_cell c) Ops.O.(Ops.cast v Int32 * i32 2) ]

(* [c[0] = int (sqrt 16) + int (sqrt 9)]: the kernel calls [sqrt], and so does
   the body [root] it calls. *)
let extern_in_body () =
  let sqrt = Ops.native ~returns:(Ops.Scalar Float64) (Ops.Symbol "sqrt") in
  let sqrt_int x =
    Ops.cast (Ops.call sqrt [ Ops.float ~dtype:Float64 x ]) Int32
  in
  let root =
    let p = int_param ~addrspace:Reg ~name:"p" 0 1 in
    Ops.sink [ Ops.store (first_cell p) (sqrt_int 9.) ]
  in
  let c = int_param ~name:"C" 0 1 in
  let tmp = Shape.alloc_like ~addrspace:Reg c in
  let call = Ops.call (named "root" root) [ tmp ] in
  let three = first_cell (Ops.after tmp [ call ]) in
  named_kernel "extern_in_body"
    [ Ops.store (first_cell c) Ops.O.(sqrt_int 16. + three) ]

(* The kernel calls [h], which calls [axpy 2] and [cbrt], then [axpy 3] and
   [sqrt]: two externs, one met first inside a body, and two bodies of one name,
   one met first inside another body. From [c] zeros and [a = 1..4], [c] becomes
   [2a], then [c[0] + 3], then [c + 3a], then [c[0] + 4]. *)
let ordered_callees () =
  let cbrt = Ops.native ~returns:(Ops.Scalar Float64) (Ops.Symbol "cbrt")
  and sqrt = Ops.native ~returns:(Ops.Scalar Float64) (Ops.Symbol "sqrt") in
  let of_f f x = Ops.cast (Ops.call f [ Ops.float ~dtype:Float64 x ]) Int32 in
  let h =
    let out = int_param ~name:"out" 0 4 and x = int_param ~name:"x" 1 4 in
    let out = Ops.after out [ Ops.call (named "axpy" (axpy 2)) [ out; x ] ] in
    Ops.sink
      [ Ops.store (first_cell out) Ops.O.(first_cell out + of_f cbrt 27.) ]
  in
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 4 in
  let c2 = Ops.after c [ Ops.call (named "h" h) [ c; a ] ] in
  let c3 = Ops.after c [ Ops.call (named "axpy" (axpy 3)) [ c2; a ] ] in
  named_kernel "ordered_callees"
    [ Ops.store (first_cell c3) Ops.O.(first_cell c3 + of_f sqrt 16.) ]

(* The names that follow [prefix] up to the first ['('] on [source]'s lines that
   start with it, in order. *)
let names_after prefix source =
  List.filter_map
    (fun line ->
      if String.starts_with ~prefix line then
        let rest =
          String.sub line (String.length prefix)
            (String.length line - String.length prefix)
        in
        Some (List.hd (String.split_on_char '(' rest))
      else None)
    (String.split_on_char '\n' source)

let runs_on_host k inputs expected () =
  let prg = Codegen.to_program (k ()) (Lazy.force host_clang) in
  equal (array Dtypes.value) (int_values expected)
    (List.assoc 0 (Run.on_host prg inputs))

(* [a[0] = [42][a[1]]]: a one-lane stack read at a runtime index, 0, the only
   index in bounds. *)
let one_lane_stack () =
  let a = int_param ~name:"a" 0 2 in
  let lane = Ops.load (element a (Ops.int 1)) [] in
  named_kernel "stack"
    [
      Ops.store (first_cell a)
        (Ops.index (Ops.v Op.Stack ~src:[ i32 42 ]) [ lane ]);
    ]

let stacks =
  group "stacks"
    [
      test "a one-lane stack read at a runtime index is its lane"
        (runs_on_host one_lane_stack [ (0, int_values [ 0; 0 ]) ] [ 42; 0 ]);
    ]

(* [c[t * 64 + l] = a[t * 64 + 63 - l] + 1] on CUDA, as [k ~trips] computes
   it. *)
let reversed_on_cuda k =
  let d, r = cuda_in_c () in
  let trips = 2 in
  let a = Array.init (trips * threads) Fun.id in
  let expected =
    Array.init (trips * threads) (fun i ->
        let t = i / threads and l = i mod threads in
        a.((t * threads) + threads - 1 - l) + 1)
  in
  let prg = compiled_for r (k ~trips ()) in
  let inputs = [ (1, int_values (Array.to_list a)) ] in
  equal (array Dtypes.value)
    (int_values (Array.to_list expected))
    (List.assoc 0 (Run.on d prg inputs))

let calls =
  group "calls in a kernel"
    [
      test "an external function writes through its pointer argument"
        (runs_on_host call_out [] [ 4; 5 ]);
      test "an external function returns its value"
        (runs_on_host call_ret [] [ 8 ]);
      test "a body calls an external function the kernel declares once"
        (fun () ->
          let prg =
            Codegen.to_program (extern_in_body ()) (Lazy.force host_clang)
          in
          equal int 1 (occurrences "extern void sqrt();" (source prg));
          equal (array Dtypes.value) (int_values [ 7 ])
            (List.assoc 0 (Run.on_host prg [])));
      (* C refuses a call of a function not declared before it *)
      test
        "a kernel whose bodies call externs and one another declares each \
         before its first call"
        (runs_on_host ordered_callees
           [ (1, int_values [ 1; 2; 3; 4 ]) ]
           [ 12; 10; 15; 20 ]);
      test "a nested call runs its body twice through registers"
        (runs_on_host nested_calls
           [ (1, int_values [ 0; 1; 2; 3 ]) ]
           [ 11; 14; 19; 26 ]);
      test "a call in a loop runs once per element"
        (runs_on_host call_loop
           [ (1, int_values [ 1; 2; 3; 4 ]) ]
           [ 3; 6; 9; 12 ]);
      test "a call in an optimised kernel runs once per element"
        (runs_on_host call_optimised
           [ (1, int_values (List.init 16 Fun.id)) ]
           (List.init 16 (fun x -> 4 * x)));
      test "a call of a program not yet compiled runs its instructions"
        (fun () ->
          runs_on_host
            (fun () -> program_call (linearized_body (mul_kernel ())))
            [ (1, int_values [ 1; 2; 3; 4 ]) ]
            [ 3; 6; 9; 12 ] ());
      cases "a call of a program not yet compiled whose store is gated"
        ~id:(fun (name, _, _) -> name)
        gated_bodies
        (fun (_, body, stored) ->
          let prg =
            Codegen.to_program
              (program_call (linearized_body body))
              (Lazy.force host_clang)
          in
          let out = Run.on_host prg [ (1, int_values [ 1; 2; 3; 4 ]) ] in
          equal (array Dtypes.value) (int_values stored)
            (Array.sub (List.assoc 0 out) 0 2));
      test "a call of a program linearized for a launch is refused" (fun () ->
          let body =
            Codegen.linearize (mul_kernel ()) (Lazy.force host_clang)
          in
          let host = Lazy.force host_clang in
          raises_match (Exn.invalid_arg ~sub:"packed") (fun () ->
              ignore (Codegen.to_program (program_call body) host)));
      test "a call of a compiled program is refused" (fun () ->
          let body =
            Codegen.to_program (mul_kernel ()) (Lazy.force host_clang)
          in
          let refused ren =
            raises_match (Exn.invalid_arg ~sub:"compiled program") (fun () ->
                let caller = program_call ~precompile:true body in
                ignore (Codegen.to_program caller ren))
          in
          refused (Lazy.force host_clang);
          refused (instructing (fresh_table ())));
      test "a body's load that no store orders reads what was there before"
        (runs_on_host call_unordered
           [ (1, int_values [ 3; 5; 7; 9 ]) ]
           [ 3; 5; 7; 9 ]);
      test "a call passes a scalar argument to its body"
        (runs_on_host call_scalar
           [ (1, int_values [ 1; 2; 3; 4 ]) ]
           [ 1; 3; 5; 7 ]);
      test "a call's gated store writes where its gate holds"
        (runs_on_host gated_call [ (1, int_values [ 2 ]) ] [ 1; 1; 8; 1 ]);
      test
        "a kernel's variables take the slots after its own parameters, not its \
         calls' bodies'" (fun () ->
          let prg =
            Codegen.to_program (call_then_variable ()) (Lazy.force host_clang)
          in
          let slot v = match Ops.arg v with Param p -> p.slot | _ -> -1 in
          (match Ops.arg prg with
          | Program p -> equal (list int) [ 2 ] (List.map slot (scalars_of p))
          | _ -> fail "to_program made no program");
          equal (array Dtypes.value)
            (int_values [ 6; 11 ])
            (List.assoc 0
               (Run.on_host ~vars:[ ("n", 5) ] prg [ (1, int_values [ 3 ]) ])));
      test
        "a kernel numbers the storage it makes after its own, not its calls' \
         bodies'" (fun () ->
          let prg =
            Codegen.to_program (call_then_sum ()) (Lazy.force host_clang)
          in
          let registers =
            List.filter_map
              (fun u ->
                match (Ops.op u, Ops.arg u) with
                | Buffer, Param p when p.addrspace = Reg -> Some p.slot
                | _ -> None)
              (Ops.toposort ~calls:Skip (Ops.nth prg 1))
          in
          (* the sum's accumulator is allocated at 0, then numbered as a buffer
             after it *)
          equal (list int) [ 1 ] registers;
          equal (array Dtypes.value)
            (int_values [ 4; 10 ])
            (List.assoc 0 (Run.on_host prg [ (1, int_values [ 3; 2; 1; 4 ]) ])));
      test "a loop of a call's body is not the kernel's, though the same node"
        (fun () ->
          (* the premise: a body's range of size 4 and identity 0 is the node of
             the kernel's *)
          satisfies ~claim:"is the node of the kernel's loop" Uops.uop
            (fun r -> r == loop 4 0)
            (loop 4 0);
          runs_on_host call_body_range
            [ (1, int_values [ 1; 2; 3; 4 ]) ]
            [ 2; 3; 4; 5 ] ());
      test "bodies of one name traced apart are two functions" (fun () ->
          let prg =
            Codegen.to_program (two_bodies ()) (Lazy.force host_clang)
          in
          let src = source prg in
          equal int 1 (occurrences "static inline  void axpy(" src);
          equal int 1 (occurrences "static inline  void axpy_1(" src);
          equal (array Dtypes.value)
            (int_values [ 6; 11; 16; 21 ])
            (List.assoc 0 (Run.on_host prg [ (1, int_values [ 1; 2; 3; 4 ]) ])));
      test "a HIP kernel defines the functions it calls, as device functions"
        (fun () ->
          let hip = renderer_for (target "AMD" "HIP" "gfx1100") in
          let src = source (Codegen.to_program (two_bodies ()) hip) in
          let fn = "static inline __attribute__((device)) void " in
          equal (list string) [ "axpy"; "axpy_1" ] (names_after fn src));
      test "a CUDA kernel defines the functions it calls, as device functions"
        (fun () ->
          let src = source (Codegen.to_program (two_bodies ()) sm_89) in
          let fn = "static inline __device__ void " in
          equal (list string) [ "axpy"; "axpy_1" ] (names_after fn src));
      test "a Metal kernel defines the functions it calls" (fun () ->
          let src = source (Codegen.to_program (two_bodies ()) (metal ())) in
          let fn = "static inline  void " in
          equal (list string) [ "axpy"; "axpy_1" ] (names_after fn src));
      test "one body called twice is one function" (fun () ->
          let prg =
            Codegen.to_program (nested_calls ()) (Lazy.force host_clang)
          in
          equal int 1 (occurrences "static inline  void incr(" (source prg));
          equal int 2 (occurrences "  incr(" (source prg)));
      test "a call of a sink without a name is refused" (fun () ->
          let p = int_param ~name:"p" 0 1 in
          let body = Ops.sink [ Ops.store (first_cell p) (i32 1) ] in
          let c = int_param ~name:"C" 0 1 in
          let k = named_kernel "unnamed" [ Ops.call body [ first_cell c ] ] in
          raises_match (Exn.invalid_arg ~sub:"needs a body with a name")
            (fun () -> Codegen.to_program k (Lazy.force host_clang)));
      test "a kernel reads what a call writes to local memory after a barrier"
        (fun () ->
          let hip = renderer_for (target "AMD" "HIP" "gfx1100") in
          let lin = Codegen.linearize (local_call ~trips:1 ()) hip in
          barrier_between (Ops.src (Ops.nth lin 1)) (is Call) reads_local);
      test
        "a loop whose call writes local memory the loop reads ends with a \
         barrier" (fun () ->
          equal op Barrier (loop_body (local_call ~trips:2 ())));
      test
        "a loop whose call reads local memory the loop writes ends with a \
         barrier" (fun () ->
          equal op Barrier (loop_body (local_get ~trips:2 ())));
      test "threads read what other warps' calls wrote to local memory, on CUDA"
        (fun () -> reversed_on_cuda local_call);
      test "calls read what other warps wrote to local memory, on CUDA"
        (fun () -> reversed_on_cuda local_get);
      test "a volatile parameter of a body is volatile in its function"
        (fun () ->
          let prg =
            Codegen.to_program (volatile_call ()) (Lazy.force host_clang)
          in
          let src = source prg in
          equal int 1 (occurrences "fence(volatile int* " src));
    ]

(* Integer powers *)

(* [c[i] = a[i] ** b[i]] over [n] int32 elements. *)
let int_power n () =
  let c = int_param ~name:"C" 0 n
  and a = int_param ~name:"A" 1 n
  and b = int_param ~name:"B" 2 n in
  let i = loop n 0 in
  named_kernel "int_power"
    [
      Ops.end_
        (Ops.store (element c i) (Ops.alu (element a i) Op.Pow [ element b i ]))
        [ i ];
    ]

(* [a ** b] at int32 by repeated products: a product wraps at the type, and a
   negative power is 0 but for the bases 1 and -1. *)
let int32_power a b =
  if b < 0 then
    match a with 1 -> 1 | -1 -> if b land 1 = 0 then 1 else -1 | _ -> 0
  else
    let rec go acc x e =
      if e = 0 then acc
      else
        go
          (if e land 1 = 1 then Int32.mul acc x else acc)
          (Int32.mul x x) (e lsr 1)
    in
    Int32.to_int (go 1l (Int32.of_int a) b)

let power_lanes = 16

(* Bases and powers: small and int32-wide bases, powers from -6 to 40 and up to
   2^30. *)
let powers =
  let open Gen in
  let base =
    frequency
      [ (3, int_range (-3) 3); (1, int_range (-0x8000_0000) 0x7fff_ffff) ]
  and power =
    frequency [ (3, int_range (-6) 40); (1, int_range 0 (1 lsl 30)) ]
  in
  array ~size:(constant power_lanes) (pair base power)

(* The rows the power's fix states, padded with [2 ** 3]. *)
let power_examples =
  let row l =
    Array.of_list (l @ List.init (power_lanes - List.length l) (fun _ -> (2, 3)))
  in
  [
    row [ (11, 7); (3, 40); (2, 31); (-3, 21); (7, 1 lsl 30) ];
    row [ (0, -1); (1, -5); (-1, -5); (1, -6); (-1, -6) ];
  ]

let int_powers =
  prop ~count:30 ~examples:power_examples
    "an integer power is the repeated product at its type" powers (fun lanes ->
      let wraps (a, b) =
        b > 0
        && abs a >= 2
        && Float.of_int b *. Float.log2 (Float.of_int (abs a)) >= 31.
      in
      cover "a product that wraps" (Array.exists wraps lanes);
      cover "a negative power of 1 or -1"
        (Array.exists (fun (a, b) -> b < 0 && abs a = 1) lanes);
      cover "a negative power of another base"
        (Array.exists (fun (a, b) -> b < 0 && abs a <> 1) lanes);
      cover "a power past 31" (Array.exists (fun (_, b) -> b > 31) lanes);
      let prg =
        Codegen.to_program (int_power power_lanes ()) (Lazy.force host)
      in
      let column f = int_values (Array.to_list (Array.map f lanes)) in
      equal (array Dtypes.value)
        (column (fun (a, b) -> int32_power a b))
        (List.assoc 0 (Run.on_host prg [ (1, column fst); (2, column snd) ])))

(* Powers by exponents of any size

   An exponent is a number, not a value of its base's type: a weak literal or a
   weak expression past the base's type must not wrap there. [powered dt b e] is
   the power on [dt]'s bits, by squares and products at the type's width: an
   integer to a negative power truncates towards 0, so it is 0 but for 1 and, in
   a signed type, -1. Its kernel is one per type, compiled once; Clang takes
   most of two seconds for the eight, cold. *)

let powered dt b e : Dtype.value =
  let two = Bigint.of_int 2 in
  if Bigint.sign e >= 0 then begin
    let m = Bigint.shift_left Bigint.one (Dtype.bitsize dt) in
    let rec go acc b e =
      if Bigint.sign e = 0 then acc
      else
        let acc =
          if Bigint.divisible e two then acc else Bigint.(rem (mul acc b) m)
        in
        go acc Bigint.(rem (mul b b) m) (Bigint.shift_right e 1)
    in
    Dtype.truncate dt (`Int (go Bigint.one (Bigint.rem b m) e))
  end
  else if Bigint.equal b Bigint.one then `Int Bigint.one
  else if Dtype.mem dt Dtype.sints && Bigint.equal b Bigint.minus_one then
    `Int (if Bigint.divisible e two then Bigint.one else Bigint.minus_one)
  else `Int Bigint.zero

(* Exponents around 0, 1, -1, the width, and 2^8, 2^16 and 2^32. *)
let pow_exponents dt =
  let width = Bigint.of_int (Dtype.bitsize dt) in
  List.sort_uniq Bigint.compare
    (List.concat_map around
       (Bigint.of_int (-1) :: Bigint.zero :: Bigint.one :: width
       :: List.map power [ 8; 16; 32 ]))

let pow_lanes = 8
let pow_v = "pow_v"

(* The kernel's powers: of the base in slot 0, by the exponents in slot 1, by
   each literal exponent, and by each as a weak expression [v + e - 2] of a
   variable bound at 2. Each power is stored to its own slot from 2. *)
let pow_kernel dt =
  let i = Ops.range ~axis_type:Weak (Int pow_lanes) [ 0 ] in
  let at slot = Ops.index (Shape.placeholder ~slot [ pow_lanes ] dt) [ i ] in
  let x = at 0 and loaded = at 1 in
  let v = Ops.variable pow_v (`Int Bigint.zero) (`Int (Bigint.of_int 3)) in
  let lit c = Ops.const (`Int c) in
  let pow e = Ops.alu x Op.Pow [ e ] in
  let es = pow_exponents dt in
  let values =
    (pow loaded :: List.map (fun e -> pow (lit e)) es)
    @ List.map
        (fun e -> Ops.pow x Ops.O.(v + lit (Bigint.sub e (Bigint.of_int 2))))
        es
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"powers" ~opts_to_apply:[] ())
    [
      Ops.end_
        (Ops.group (List.mapi (fun j p -> Ops.store (at (j + 2)) p) values))
        [ i ];
    ]

let pow_program =
  let compiled = Hashtbl.create 16 in
  fun d dt ->
    let key = (Run.target d, dt) in
    match Hashtbl.find_opt compiled key with
    | Some prg -> prg
    | None ->
        let prg = Codegen.to_program (pow_kernel dt) (Run.renderer d) in
        Hashtbl.replace compiled key prg;
        prg

let pow_compute d (dt, xs, es) =
  let literals = pow_exponents dt in
  let two = Bigint.of_int 2 in
  let n_stores = 1 + (2 * List.length literals) in
  cover "an exponent past the width"
    (List.exists
       (fun e -> Bigint.gt e (Bigint.of_int (Dtype.bitsize dt)))
       literals);
  cover "a signed type" (List.mem dt Dtype.sints);
  cover "an unsigned type" (Dtype.is_unsigned dt);
  cover "a base of 0, 1 or -1"
    (Array.exists
       (fun x -> Bigint.leq (Bigint.abs (Dtype.Value.to_z x)) Bigint.one)
       xs);
  let zeros = Array.make pow_lanes (of_int dt 0) in
  let out =
    Run.on
      ~vars:[ (pow_v, 2) ]
      d (pow_program d dt)
      ((0, xs) :: (1, es) :: List.init n_stores (fun j -> (j + 2, zeros)))
  in
  let by e x = powered dt (Dtype.Value.to_z x) e in
  let expected =
    Array.map2 (fun x e -> by (Dtype.Value.to_z e) x) xs es
    :: List.map (fun e -> Array.map (by e) xs) literals
    @ List.map (fun e -> Array.map (by e) xs) literals
  in
  let exponent_name j =
    if j = 0 then "the loaded exponents"
    else if j <= List.length literals then
      Bigint.to_string (List.nth literals (j - 1))
    else
      Printf.sprintf "v + %s - 2"
        (Bigint.to_string (List.nth literals (j - 1 - List.length literals)))
  in
  List.iteri
    (fun j want ->
      let msg = Format.asprintf "%a ** %s" Dtype.pp dt (exponent_name j) in
      equal ~msg near_values want (List.assoc (j + 2) out))
    expected;
  (* The same kernel through the interpreter. *)
  let bound = [ (pow_v, `Int two) ] in
  let writes =
    Interpreter.writes ~vars:bound ~buffers:[ (0, xs); (1, es) ] (pow_kernel dt)
  in
  let want =
    List.concat
      (List.mapi
         (fun j vs -> Array.to_list (Array.mapi (fun i v -> (j + 2, i, v)) vs))
         expected)
  in
  let pp_write ppf (s, i, v) =
    Format.fprintf ppf "(%d,%d,%a)" s i Dtype.pp_const (v :> Dtype.const)
  in
  equal
    ~msg:(Format.asprintf "%a through the interpreter" Dtype.pp dt)
    (Testable.list (Testable.make ~pp:pp_write ~equal:( = )))
    want writes

let pow_gen =
  let open Gen in
  let* dt = of_list ~pp:Dtype.pp Dtype.ints in
  let bases = edges dt @ List.map (of_int dt) [ 3; 5; -2 ] in
  let any = map (of_int dt) int in
  let exponents =
    (* Exponents of the base's type: 0, 1, -1, 2, the width and the type's
       greatest value, those its type holds. *)
    List.filter_map
      (fun n ->
        let e = Dtype.Value.of_int n in
        if Dtype.Value.(e >= Dtype.min dt && e <= Dtype.max dt) then Some e
        else None)
      [ 0; 1; -1; 2; Dtype.bitsize dt; 127; 255 ]
    @ [ Dtype.max dt ]
  in
  let+ xs =
    array ~size:(constant pow_lanes)
      (frequency [ (3, of_list bases); (1, any) ])
  and+ es = array ~size:(constant pow_lanes) (of_list exponents) in
  (dt, xs, es)

let pow_prop =
  prop "a power by an exponent of any size computes the power" ~count:40
    (Gen.with_pp
       (fun ppf (dt, xs, es) ->
         Format.fprintf ppf "%a: %a ** %a" Dtype.pp dt
           (Testable.pp (array Dtypes.value))
           xs
           (Testable.pp (array Dtypes.value))
           es)
       pow_gen)
    (fun c -> pow_compute Rig.host c)

(* Effects run as often as written

   Merging two ranges, shrinking one to its guards and collapsing a reduction
   each change how often the nodes inside run. A store, a call and code written
   in the target's language act each time they run, so each kernel here reads
   back what its effects wrote: merged, shrunk or collapsed around one, they
   would write elsewhere, less often or in another order. *)

let effect_loop n axis = Ops.range ~axis_type:Loop (Int n) [ axis ]
let effect_kernel l = Ops.sink ~kernel:(Ops.kernel_info ~opts_to_apply:[] ()) l

(* The contents of the buffers of slots [slots] after one run of [k ()] on the
   host, compiled by [on], each slot starting as [inputs] gives it, or as
   zeros. *)
let effects_of ?vars ?(on = host) k inputs slots =
  let out =
    Run.on_host ?vars (Codegen.to_program (k ()) (Lazy.force on)) inputs
  in
  List.map (fun s -> List.assoc s out) slots

let writes ?vars ?on k inputs expected () =
  equal
    (list (array Dtypes.value))
    (List.map int_values expected)
    (effects_of ?vars ?on k inputs (List.init (List.length expected) Fun.id))

(* [C[q] = 1] over [q], and [D[4q + r] = 1] where [q < 2] and [r < 2]: [q] is
   unguarded in [C], so it keeps its four steps after [r] shrinks to its
   guard. *)
let ungated_index () =
  let q = effect_loop 4 0 and r = effect_loop 4 1 in
  let c = int_param ~name:"C" 0 4 and d = int_param ~name:"D" 1 16 in
  let guard = Ops.O.((q < int 2) land (r < int 2)) in
  let d_at = element d (Shape.valid Ops.O.((q * int 4) + r) guard) in
  effect_kernel
    [
      Ops.end_
        (Ops.group [ Ops.store (element c q) (i32 1); Ops.store d_at (i32 1) ])
        [ q; r ];
    ]

(* [C[0]] counts once per step of [i] or of [o], so it counts to 4: merged, [o]
   and [i] would make it count to 16. *)
let after_domain store () =
  let o = effect_loop 4 0 and i = effect_loop 4 1 in
  let c = int_param ~name:"C" 0 1 and a = int_param ~name:"A" 1 1 in
  effect_kernel [ Ops.end_ (store o i c a) [ o; i ] ]

let after_domains =
  let incr cell = Ops.store cell Ops.O.(cell + i32 1) in
  [
    ( "ordered after the inner range",
      fun _ i c _ -> incr (first_cell (Ops.after c [ i ])) );
    ( "ordered after the outer range, beside a store after both",
      fun o i c a ->
        Ops.group
          [
            incr (first_cell (Ops.after c [ o ]));
            Ops.store (first_cell (Ops.after a [ o; i ])) (i32 1);
          ] );
    ( "read after the outer range, stored after both",
      fun o i c _ ->
        Ops.store
          (first_cell (Ops.after c [ o; i ]))
          Ops.O.(Ops.load (first_cell (Ops.after c [ o ])) [] + i32 1) );
  ]

(* [C[c o] += 1] beside [B[4o + i] = 1]: [C] is indexed by [o] alone, so each of
   its two cells counts to 2. *)
let index_domain cell () =
  let o = effect_loop 4 0 and i = effect_loop 4 1 in
  let c = int_param ~name:"C" 0 2 and b = int_param ~name:"B" 1 16 in
  let cell = element c (cell o) in
  effect_kernel
    [
      Ops.end_
        (Ops.group
           [
             Ops.store cell Ops.O.(cell + i32 1);
             Ops.store (element b Ops.O.((o * int 4) + i)) (i32 1);
           ])
        [ o; i ];
    ]

(* The sum over [r0], [r1] and [r2] of the sum over [r1] of [A[r2]], [A] ones:
   the inner sum closes [r1] alone, so [r0] and [r1] stay apart, and the result
   is [4 * 4 * 4 * 4]. *)
let inner_reduce () =
  let r n = Ops.range ~axis_type:Upcast (Int 4) [ n ] in
  let r0 = r 0 and r1 = r 1 and r2 = r 2 in
  let c = int_param ~name:"C" 0 1 and a = int_param ~name:"A" 1 4 in
  let inner = Ops.reduce (element a r2) Op.Add [ r1 ] in
  effect_kernel
    [ Ops.store (first_cell c) (Ops.reduce inner Op.Add [ r0; r1; r2 ]) ]

(* A sum over [a], [k] and [b] whose value stores [S[0] * 10 + A[2a + b]] into
   [S[0]], directly or through a call: the sum loops [a], [k], [b] in order, and
   [S]'s digits are the elements it visits. *)
let reduce_order ~call () =
  let a = effect_loop 2 0 and k = effect_loop 2 1 and b = effect_loop 2 2 in
  let o = int_param ~name:"O" 0 1
  and s = int_param ~name:"S" 1 1
  and x = int_param ~name:"A" 2 4 in
  let elt = element x Ops.O.((a * int 2) + b) in
  let digit s x =
    Ops.store (first_cell s) Ops.O.((first_cell s * i32 10) + x)
  in
  let write =
    if call then
      let update =
        let s = int_param ~name:"S" 0 1 and x = int_param ~name:"A" 1 1 in
        Ops.sink [ digit s (first_cell x) ]
      in
      Ops.call (named "update" update) [ Ops.after s [ k ]; elt ]
    else digit (Ops.after s [ a; k; b ]) elt
  in
  effect_kernel
    [
      Ops.store (first_cell o)
        (Ops.reduce (Ops.after elt [ write ]) Op.Add [ a; k; b ]);
    ]

(* [S[0] = S[0] * 10 + A[2y + x]], the end listing [y] before [x]: loops nest by
   axis, so [x] is outer, and [S]'s digits are [A[0]], [A[2]], [A[1]],
   [A[3]]. *)
let loop_order () =
  let x = effect_loop 2 0 and y = effect_loop 2 1 in
  let s = int_param ~name:"S" 0 1 and a = int_param ~name:"A" 1 4 in
  let cell = first_cell (Ops.after s [ x; y ]) in
  effect_kernel
    [
      Ops.end_
        (Ops.store cell
           Ops.O.((cell * i32 10) + element a Ops.O.((y * int 2) + x)))
        [ y; x ];
    ]

(* [C[2 r0 + r1] += 1] where [r0 < 2]: the merged range of 8 shrinks to 4, a
   range the same node as [r0], which is not shrunk again to 2. *)
let merge_then_shrink () =
  let r0 = effect_loop 4 0 and r1 = effect_loop 2 1 in
  let c = int_param ~name:"C" 0 8 in
  let cell =
    element c (Shape.valid Ops.O.((r0 * int 2) + r1) Ops.O.(r0 < int 2))
  in
  effect_kernel [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r0; r1 ] ]

(* [C[0] = r] at each step of [r], beside [D[r] = 1] where [r < 2], [C]'s store
   unguarded or guarded by [r >= 2]: [r] keeps its four steps. *)
let ungated_store ~gated () =
  let r = effect_loop 4 0 in
  let c = int_param ~name:"C" 0 1 and d = int_param ~name:"D" 1 4 in
  let c_at =
    if gated then element c (Shape.valid (Ops.int 0) Ops.O.(lnot (r < int 2)))
    else first_cell c
  in
  effect_kernel
    [
      Ops.end_
        (Ops.group
           [
             Ops.store c_at (Ops.cast r Int32);
             Ops.store (element d (Shape.valid r Ops.O.(r < int 2))) (i32 1);
           ])
        [ r ];
    ]

(* [C], a matrix of 4 by 4 viewed as [2; 2; 4], stored at [i, 0] where [j = 0],
   four lanes of [j + 10]: the reshape moves the gated index into another. *)
let gated_rows () =
  let i = effect_loop 2 0 and j = effect_loop 3 1 in
  let c = Shape.reshape (int_param ~name:"C" 0 16) [ Int 4; Int 4 ] in
  let rows = Shape.reshape c [ Int 2; Int 2; Int 4 ] in
  let dst = Ops.index rows [ Shape.valid i Ops.O.(j < int 1); Ops.int 0 ] in
  effect_kernel
    [ Ops.end_ (Shape.store dst Ops.O.(Ops.cast j Int32 + i32 10)) [ i; j ] ]

(* [C], 16 elements viewed as [4; 2; 2], stored 7 at [i, j, 0] where [j = 0]. *)
let gated_elements () =
  let i = effect_loop 4 0 and j = effect_loop 2 1 in
  let c = Shape.reshape (int_param ~name:"C" 0 16) [ Int 4; Int 2; Int 2 ] in
  let dst = Ops.index c [ Shape.valid i Ops.O.(j < int 1); j; Ops.int 0 ] in
  effect_kernel [ Ops.end_ (Ops.store dst (i32 7)) [ i; j ] ]

(* [D[r] = 1] where [r < 4], over [r < n]: the range shrinks to the lesser of 4
   and [n]. *)
let symbolic_end () =
  let n = Ops.variable "n" (`Int Bigint.one) (`Int (Bigint.of_int 8)) in
  let r = Ops.range ~axis_type:Loop (Sym n) [ 0 ] in
  let d = int_param ~name:"D" 0 8 in
  effect_kernel
    [
      Ops.end_
        (Ops.store (element d (Shape.valid r Ops.O.(r < int 4))) (i32 1))
        [ r ];
    ]

let custom_code ?(dtype = Dtype.Void) c src =
  Ops.call (Ops.native ~returns:(Scalar dtype) (Format c)) src

(* [C[r] += 1] in the target's language, beside [D[r] = 1]. *)
let group_custom () =
  let r = effect_loop 4 0 in
  let c = int_param ~name:"C" 0 4 and d = int_param ~name:"D" 1 4 in
  effect_kernel
    [
      Ops.end_
        (Ops.group
           [
             custom_code "{0}[0] += 1;" [ element c r ];
             Ops.store (element d r) (i32 1);
           ])
        [ r ];
    ]

(* [C[r] += 1] in the target's language, beside [D[r] = 1], over 16 [r] in a
   kernel the heuristic optimises. *)
let optimised_custom () =
  let r = Ops.range ~axis_type:Weak (Int 16) [ 0 ] in
  let c = int_param ~name:"C" 0 16 and d = int_param ~name:"D" 1 16 in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"optimised_custom" ())
    [
      Ops.end_
        (Ops.group
           [
             custom_code "{0}[0] += 1;" [ element c r ];
             Ops.store (element d r) (i32 1);
           ])
        [ r ];
    ]

(* The sum over [r] of [C[r] += 1] where [r = 2]: the sum picks one step, but
   the increment runs at each. *)
let collapse_custom () =
  let r = effect_loop 4 0 in
  let c = int_param ~name:"C" 0 4 and o = int_param ~name:"O" 1 1 in
  let inc = custom_code ~dtype:Int32 "({0}[0] += 1)" [ element c r ] in
  let picked = Ops.where (Ops.eq (i32 2) (Ops.cast r Int32)) inc (i32 0) in
  effect_kernel [ Ops.store (first_cell o) (Ops.reduce picked Op.Add [ r ]) ]

(* [D[r] = (C[0] = r)] where [r < 2]: the assignment runs at each step of [r],
   so [C[0]] ends at 3. *)
let shrink_custom () =
  let r = effect_loop 4 0 in
  let c = int_param ~name:"C" 0 1 and d = int_param ~name:"D" 1 4 in
  let set =
    custom_code ~dtype:Int32 "({0}[0] = {1})" [ first_cell c; Ops.cast r Int32 ]
  in
  effect_kernel
    [
      Ops.end_
        (Ops.store (element d (Shape.valid r Ops.O.(r < int 2))) set)
        [ r ];
    ]

let frexp x out =
  let f = Ops.native ~returns:(Ops.Scalar Float64) (Ops.Symbol "frexp") in
  Ops.call f [ Ops.cast x Float64; out ]

(* [D[r] = frexp r] where [r < 2], the exponent of [r] written to [C[0]] at each
   step: [C[0]] ends as the exponent of 3. *)
let shrink_call () =
  let r = effect_loop 4 0 in
  let c = int_param ~name:"C" 0 1 and d = int_param ~name:"D" 1 4 in
  effect_kernel
    [
      Ops.end_
        (Ops.store
           (element d (Shape.valid r Ops.O.(r < int 2)))
           (Ops.cast (frexp r (first_cell c)) Int32))
        [ r ];
    ]

(* The sum over [r] of [frexp (r + 1)] where [r = 2], the exponent of [r + 1]
   written to [C[r]] at each step. *)
let collapse_call () =
  let r = effect_loop 4 0 in
  let c = int_param ~name:"C" 0 4 and o = int_param ~name:"O" 1 1 in
  let call = frexp Ops.O.(r + int 1) (element c r) in
  let picked =
    Ops.where (Ops.eq r (Ops.int 2)) Ops.O.(Ops.cast call Int32 + i32 1) (i32 0)
  in
  effect_kernel [ Ops.store (first_cell o) (Ops.reduce picked Op.Add [ r ]) ]

(* Stores of [A], from [0, 0, 5, 0], whose values wait on other stores of [A]:
   merged into one vector store, a store would wait on itself. *)
let behind_coalesced stores () =
  let a = int_param ~name:"A" 0 4 in
  effect_kernel (stores a)

let coalesced_stores =
  let store a i v = Ops.store (element a (Ops.int i)) v in
  [
    ( "a value read after a store beside it",
      (fun a ->
        [
          store a 0 (i32 7);
          store a 1
            Ops.O.(first_cell (Ops.after a [ store a 0 (i32 7) ]) + i32 5);
        ]),
      [ 7; 12; 5; 0 ] );
    ( "a constant after a store, beside a load",
      (fun a ->
        [
          store a 1
            Ops.O.(
              Ops.after (i32 1) [ store a 0 (i32 7) ]
              + Ops.load (element a (Ops.int 2)) []);
        ]),
      [ 7; 6; 5; 0 ] );
    ( "constants each after a store",
      (fun a ->
        [
          store a 1 (Ops.after (i32 1) [ store a 2 (i32 2) ]);
          store a 3 (Ops.after (i32 3) [ store a 0 (i32 10) ]);
        ]),
      [ 10; 1; 2; 3 ] );
  ]

(* [D[4j + e] = 2 * A[4j + e]] for [j < 2], through two copies of registers,
   each ended over a range of [axis_type]: the first copies [A]'s row into [r1],
   the second doubles [r1] into [r2], reading what the first stored. Upcast ends
   close no range once expanded; loop ends close one range each, the same one
   when [shared]. *)
let chained_copies (axis_type, shared) () =
  let a = int_param ~name:"A" 1 8 and d = int_param ~name:"D" 0 8 in
  let reg slot = Shape.placeholder ~slot ~addrspace:Reg [ 4 ] Int32 in
  let r1 = reg 2 and r2 = reg 3 in
  let j = effect_loop 2 0 in
  let range axis = Ops.range ~axis_type (Int 4) [ axis ] in
  let u1 = range 1 in
  let u2 = if shared then u1 else range 2 in
  let open Ops.O in
  let row u = (j * int 4) + u in
  let copy =
    Ops.end_
      (Ops.store (element r1 u1) (Ops.load (element a (row u1)) []))
      [ u1 ]
  in
  let r1 = Ops.after r1 [ copy ] in
  let doubled =
    Ops.end_
      (Ops.store (element r2 u2) (Ops.load (element r1 u2) [] * i32 2))
      [ u2 ]
  in
  let r2 = Ops.after r2 [ doubled ] in
  let out e =
    Ops.store (element d (row (int e))) (Ops.load (element r2 (int e)) [])
  in
  effect_kernel [ Ops.end_ (Ops.group (List.init 4 out)) [ j ] ]

(* [D[l] = A[2l] + A[2l + 1]] for [l < 4], through registers [r] that a first
   copy fills over [l] and [m], counting its steps in [C[0]], and a second copy
   reads over [l] alone: the second end closes a range the first closes along
   another. The first copy runs once, so [C[0]] counts to 8. *)
let crossed_ends () =
  let d = int_param ~name:"D" 0 4 and a = int_param ~name:"A" 1 8 in
  let c = int_param ~name:"C" 2 1 in
  let r = Shape.placeholder ~slot:3 ~addrspace:Reg [ 8 ] Int32 in
  let l = effect_loop 4 0 and m = effect_loop 2 1 in
  let open Ops.O in
  let cell = first_cell (Ops.after c [ m ]) in
  let copy =
    Ops.end_
      (Ops.group
         [
           Ops.store
             (element r ((l * int 2) + m))
             (Ops.load (element a ((l * int 2) + m)) []);
           Ops.store cell (cell + i32 1);
         ])
      [ l; m ]
  in
  let r = Ops.after r [ copy ] in
  let pair k = Ops.load (element r ((l * int 2) + int k)) [] in
  effect_kernel [ Ops.end_ (Ops.store (element d l) (pair 0 + pair 1)) [ l ] ]

(* [D[2l + m] = A[2l + m] - s] for [l < 4] and [m < 2], where [s] sums [A] along
   one of them within the other's loop: the store closes the range that the sum
   does, and the other, which the sum reads. *)
let less_sum along () =
  let d = int_param ~name:"D" 0 8 and a = int_param ~name:"A" 1 8 in
  let l = effect_loop 4 0 and m = effect_loop 2 1 in
  let at = Ops.O.((l * int 2) + m) in
  let x = Ops.load (element a at) [] in
  let sum = Ops.reduce x Add [ (match along with `L -> l | `M -> m) ] in
  effect_kernel [ Ops.end_ (Ops.store (element d at) Ops.O.(x - sum)) [ l; m ] ]

(* Effects whose index is one constant at every step: the effect still runs once
   per step of the loops its index reads. *)

let bounded_var name hi =
  Ops.variable name (`Int Bigint.zero) (`Int (Bigint.of_int hi))

(* [C[r // 8] += 1] over [r < bound]: the quotient is 0 at every step, so [C[0]]
   counts the steps. *)
let quotient_count bound () =
  let r = Ops.range ~axis_type:Loop bound [ 0 ] in
  let cell = element (int_param ~name:"C" 0 1) Ops.O.(r // int 8) in
  effect_kernel [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r ] ]

(* [O[r // 2] = 5] over [r < bound], a loop of at most one step: it stores only
   when the loop steps. *)
let skipped_store bound () =
  let r = Ops.range ~axis_type:Loop (bound ()) [ 0 ] in
  let out = int_param ~name:"O" 0 2 in
  effect_kernel
    [ Ops.end_ (Ops.store (element out Ops.O.(r // int 2)) (i32 5)) [ r ] ]

let one_step () : Ops.sint = Sym (bounded_var "n" 1)

(* [C[r // 8] += 1] over [r < 32] where [r < 8]: the quotient is 0 where the
   guard holds, so [C[0]] counts 8 steps. *)
let guarded_quotient () =
  let r = effect_loop 32 0 in
  let cell =
    element (int_param ~name:"C" 0 1)
      (Shape.valid Ops.O.(r // int 8) Ops.O.(r < int 8))
  in
  effect_kernel [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r ] ]

(* [C[r // 8] += 1] in the target's language over [r < n]. *)
let folded_code () =
  let r = Ops.range ~axis_type:Loop (Sym (bounded_var "n" 4)) [ 0 ] in
  let c = int_param ~name:"C" 0 1 in
  effect_kernel
    [
      Ops.end_
        (custom_code "{0}[0] += 1;" [ element c Ops.O.(r // int 8) ])
        [ r ];
    ]

(* [O[0] = r // 8] over [r < n]: the value is 0 at every step. *)
let folded_value () =
  let r = Ops.range ~axis_type:Loop (Sym (bounded_var "n" 8)) [ 0 ] in
  let value = Ops.cast Ops.O.(r // int 8) Int32 in
  effect_kernel
    [ Ops.end_ (Ops.store (first_cell (int_param ~name:"O" 0 1)) value) [ r ] ]

(* A bound of [F[0] <> 0] steps, known only when the kernel runs. *)
let flag_steps () : Ops.sint =
  let flag = Ops.load (first_cell (int_param ~name:"F" 1 1)) [] in
  Sym (Ops.cast Ops.O.(flag <> i32 0) Int32)

(* A loop nest whose bounds are constants, or variables, of at most [max_trips]
   steps, and an index of one term per loop, each a constant at every step given
   those bounds. *)

let max_trips = 4

type fold =
  | Quotient of int (* [r // k], [k >= max_trips] *)
  | Below of int (* [r < k], [k >= max_trips] *)
  | Equal of int (* [r = k], [k < 0] *)
  | Mod_one (* [r % 1] *)
  | Sum_quotient (* the sum of the nest's loops over [4 * max_trips] *)

let pp_fold ppf = function
  | Quotient k -> Format.fprintf ppf "r // %d" k
  | Below k -> Format.fprintf ppf "r < %d" k
  | Equal k -> Format.fprintf ppf "r = %d" k
  | Mod_one -> Format.pp_print_string ppf "r % 1"
  | Sum_quotient -> Format.fprintf ppf "(sum of r) // %d" (4 * max_trips)

(* The value of a term at every step. *)
let folded = function
  | Quotient _ | Equal _ | Mod_one | Sum_quotient -> 0
  | Below _ -> 1

let fold_term loops (r, fold) =
  let open Ops.O in
  match fold with
  | Quotient k -> r // int k
  | Below k -> Ops.cast (r < int k) Int32
  | Equal k -> Ops.cast (Ops.eq r (int k)) Int32
  | Mod_one -> r % int 1
  | Sum_quotient ->
      let sum = List.fold_left (fun acc r -> acc + r) (int 0) loops in
      sum // int Stdlib.(4 * max_trips)

let trips = function `Const n | `Var n -> n
let var_name i = Printf.sprintf "n%d" i

(* [C[t0 + t1 + ...] += 1] inside every loop of the nest, [ti] the term of the
   [i]th loop. A loop [`Var n] is bounded by a variable bound to [n]. *)
let folded_nest (loops, folds) () =
  let range i l =
    let bound : Ops.sint =
      match l with
      | `Const n -> Int n
      | `Var _ -> Sym (bounded_var (var_name i) max_trips)
    in
    Ops.range ~axis_type:Loop bound [ i ]
  in
  let rs = List.mapi range loops in
  let index =
    List.fold_left
      (fun acc t -> Ops.O.(acc + fold_term rs t))
      (Ops.int 0) (List.combine rs folds)
  in
  let cell = element (int_param ~name:"C" 0 8) index in
  effect_kernel [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) rs ]

let nests =
  let loop =
    Gen.frequency
      [
        (2, Gen.map (fun n -> `Const n) (Gen.int_range 1 max_trips));
        (3, Gen.map (fun n -> `Var n) (Gen.int_range 0 max_trips));
      ]
  in
  let fold =
    Gen.frequency
      [
        (2, Gen.map (fun k -> Quotient k) (Gen.int_range max_trips 9));
        (2, Gen.map (fun k -> Below k) (Gen.int_range max_trips 9));
        (1, Gen.map (fun k -> Equal k) (Gen.int_range (-3) (-1)));
        (1, Gen.constant Mod_one);
        (1, Gen.constant Sum_quotient);
      ]
  in
  let pp_loop ppf = function
    | `Const n -> Format.fprintf ppf "%d" n
    | `Var n -> Format.fprintf ppf "n=%d" n
  in
  let list pp =
    Format.pp_print_list ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ") pp
  in
  let pp ppf (loops, folds) =
    Format.fprintf ppf "loops [%a], index terms [%a]" (list pp_loop) loops
      (list pp_fold) folds
  in
  Gen.with_pp pp
    Gen.(
      let* depth = int_range 1 3 in
      pair (list ~size:(constant depth) loop) (list ~size:(constant depth) fold))

(* Every step of the nest names the same cell of [C], which counts the steps. *)
let counts_each_step ((loops, folds) as nest) =
  cover "a loop of no steps" (List.exists (fun l -> trips l = 0) loops);
  cover "a nest of several loops" (List.length loops > 1);
  cover "a variable bound"
    (List.exists (function `Var _ -> true | `Const _ -> false) loops);
  List.iter
    (fun (name, is) -> cover name (List.exists is folds))
    [
      ("a quotient", function Quotient _ -> true | _ -> false);
      ("a comparison", function Below _ | Equal _ -> true | _ -> false);
      ("a remainder by one", ( = ) Mod_one);
      ("a quotient of a sum", ( = ) Sum_quotient);
    ];
  let vars =
    List.concat
      (List.mapi
         (fun i -> function `Var n -> [ (var_name i, n) ] | `Const _ -> [])
         loops)
  in
  let steps = List.fold_left (fun acc l -> acc * trips l) 1 loops in
  let cell = List.fold_left (fun acc f -> acc + folded f) 0 folds in
  writes ~vars (folded_nest nest) []
    [ List.init 8 (fun i -> if i = cell then steps else 0) ]
    ()

(* [k], of {!Selection_kernels.loopeds}, by Clang at each of [trips]. *)
let loops_on_each_trip trips (_, k, stored) =
  let last = List.fold_left (fun n (slot, _) -> Int.max n slot) 1 stored in
  let stores trips =
    let held slot =
      let nines = List.map (Fun.const 9) trips in
      (slot, int_values (if slot = 1 then trips else nines))
    in
    let expected slot =
      Option.fold (List.assoc_opt slot stored) ~none:trips ~some:(fun f ->
          List.mapi f trips)
    in
    writes ~on:host_clang (Fun.const k)
      (List.init (last + 1) held)
      (List.init (last + 1) expected)
      ()
  in
  List.iter stores trips

(* Code that counts its runs in [C[0]], on the whole of [C] and on [r // 8] over
   [r < n], which is 0 at every step. *)
let folded_argument () =
  let r = Ops.range ~axis_type:Loop (Sym (bounded_var "n" 8)) [ 0 ] in
  let count = custom_code "{0}[0] += 1 + {1};" in
  let args = [ int_param ~name:"C" 0 1; Ops.cast Ops.O.(r // int 8) Int32 ] in
  effect_kernel [ Ops.end_ (count args) [ r ] ]

(* Code on [r // 8] alone over [r < n]. *)
let folded_value_alone () =
  let r = Ops.range ~axis_type:Loop (Sym (bounded_var "n" 8)) [ 0 ] in
  let value = Ops.cast Ops.O.(r // int 8) Int32 in
  effect_kernel [ Ops.end_ (custom_code "(void){0};" [ value ]) [ r ] ]

(* [8] threads share [m]: each stores its element, and then [m[r // 8]] at each
   [r] below a bound that every thread loads after that store. *)
let shared_after_bound () =
  let l = Ops.range ~axis_type:Local (Int 8) [ 0 ] in
  let m = Shape.placeholder ~slot:4 ~addrspace:Local [ 8 ] Int32 in
  let out = int_param ~name:"O" 0 8 and bound = int_param ~name:"B" 1 1 in
  let stored = Ops.store (element m l) (i32 1) in
  let flag = Ops.load (first_cell (Ops.after bound [ stored ])) [] in
  let trips = Ops.where Ops.O.(flag <> i32 0) (i32 8) (i32 0) in
  let r = Ops.range ~axis_type:Loop ~dtype:Int32 (Sym trips) [ 1 ] in
  let again = Ops.store (element m Ops.O.(l + (r // i32 8))) (i32 2) in
  let ended = Ops.after m [ Ops.end_ again [ r ] ] in
  effect_kernel
    [
      Ops.end_ (Ops.store (element out l) (Ops.load (element ended l) [])) [ l ];
    ]

(* [k], of {!Selection_kernels.summed_in_lanes}, by Clang. *)
let sums_in_lanes (_, k, left) =
  let sums xs =
    let left = left xs in
    let nines = List.map (Fun.const 9) left in
    writes ~on:host_clang (Fun.const k)
      [ (0, int_values nines); (1, int_values xs) ]
      [ left; xs ] ()
  in
  List.iter sums [ [ 1; 5; 0; 9; 1; 0; 2; 7 ]; List.init 8 (Fun.const 0) ]

let lane_sums =
  cases "lanes sum"
    ~id:(fun (name, _, _) -> name)
    Selection_kernels.summed_in_lanes sums_in_lanes

let folded_effects =
  group "effects at an index that folds run as often as written"
    [
      cases "a loop of as many trips as it is told"
        ~id:(fun (name, _, _) -> name)
        Selection_kernels.loopeds
        (loops_on_each_trip Selection_kernels.[ own_trips; no_trips ]);
      cases "a loop of no trip stores nothing, by"
        ~id:(fun (name, _, _) -> name)
        Selection_kernels.tripless
        (loops_on_each_trip [ Selection_kernels.no_trips ]);
      cases "code on a value that folds runs once per step" ~id:string_of_int
        [ 0; 5; 8 ] (fun n ->
          writes ~on:host_clang
            ~vars:[ ("n", n) ]
            folded_argument [] [ [ n ] ] ());
      test "so does code on that value alone" (fun () ->
          let k = Codegen.full_rewrite_to_sink (folded_value_alone ()) sm_89 in
          let calls = List.filter (is Call) (Ops.toposort ~calls:Skip k) in
          equal (list int) [ 1 ]
            (List.map (fun c -> Ops.Nodes.cardinal (Ops.ranges c)) calls));
      test "a loop whose bound follows a shared store takes no barrier"
        (fun () ->
          let lin = Codegen.linearize (shared_after_bound ()) sm_89 in
          let linear = Ops.src (Ops.nth lin 1) in
          let loops = List.filter (is Range) linear in
          equal int ~msg:"loops" 1 (List.length loops);
          equal bool ~msg:"a barrier inside" false
            (barrier_inside linear (List.hd loops)));
      cases "a store at a quotient that is 0 counts its loop's steps"
        ~id:(fun (name, _, _) -> name)
        [
          ("a constant loop of 8", (fun () : Ops.sint -> Int 8), []);
          ( "a variable loop of 0",
            (fun () : Ops.sint -> Sym (bounded_var "n" 8)),
            [ ("n", 0) ] );
          ( "a variable loop of 5",
            (fun () : Ops.sint -> Sym (bounded_var "n" 8)),
            [ ("n", 5) ] );
          ( "a variable loop of 8",
            (fun () : Ops.sint -> Sym (bounded_var "n" 8)),
            [ ("n", 8) ] );
        ]
        (fun (_, bound, vars) ->
          let steps = match vars with [ (_, n) ] -> n | _ -> 8 in
          writes ~vars (quotient_count (bound ())) [] [ [ steps ] ] ());
      cases "a store in a loop of at most one step stores only when it steps"
        ~id:(fun (name, _, _, _, _) -> name)
        [
          ("a variable loop of 0", one_step, [ ("n", 0) ], [], [ [ 0; 0 ] ]);
          ("a variable loop of 1", one_step, [ ("n", 1) ], [], [ [ 5; 0 ] ]);
          ( "a loop of a flag that is 0",
            flag_steps,
            [],
            [ (1, int_values [ 0 ]) ],
            [ [ 0; 0 ]; [ 0 ] ] );
          ( "a loop of a flag that is 1",
            flag_steps,
            [],
            [ (1, int_values [ 1 ]) ],
            [ [ 5; 0 ]; [ 1 ] ] );
        ]
        (fun (_, bound, vars, inputs, expected) ->
          writes ~vars (skipped_store bound) inputs expected ());
      cases "a store of a value that folds stores only when its loop steps"
        ~id:(fun (name, _, _) -> name)
        [ ("a loop of 0", 0, [ 7 ]); ("a loop of 5", 5, [ 0 ]) ]
        (fun (_, n, expected) ->
          writes
            ~vars:[ ("n", n) ]
            folded_value
            [ (0, int_values [ 7 ]) ]
            [ expected ] ());
      test "a store at a guarded quotient that is 0 counts the guarded steps"
        (writes guarded_quotient [] [ [ 8 ] ]);
      cases
        "code in the target's language at an index that folds runs at each step"
        ~id:(fun n -> Printf.sprintf "a loop of %d" n)
        [ 0; 4 ]
        (fun n ->
          writes ~on:host_clang ~vars:[ ("n", n) ] folded_code [] [ [ n ] ] ());
      prop ~count:40
        ~examples:
          [ ([ `Var 0 ], [ Sum_quotient ]); ([ `Const 2 ], [ Mod_one ]) ]
        "a store at an index that folds runs once per step of its loops" nests
        counts_each_step;
    ]

let effects =
  group "effects run as often as written"
    [
      test "an index unguarded in one store keeps its range's steps"
        (writes ungated_index []
           [
             [ 1; 1; 1; 1 ]; [ 1; 1; 0; 0; 1; 1; 0; 0; 0; 0; 0; 0; 0; 0; 0; 0 ];
           ]);
      cases "a store ordered after a range runs once per step" ~id:fst
        after_domains (fun (_, store) ->
          writes (after_domain store) [] [ [ 4 ] ] ());
      cases "a store indexed by one of two merged ranges counts its own" ~id:fst
        [
          ("by a quotient", fun o -> Ops.O.(o // int 2));
          ("by a comparison", fun o -> Ops.cast Ops.O.(o < int 2) Int32);
        ]
        (fun (_, cell) -> writes (index_domain cell) [] [ [ 2; 2 ] ] ());
      test "a reduction closing one range keeps it apart from the others"
        (writes inner_reduce [ (1, int_values [ 1; 1; 1; 1 ]) ] [ [ 256 ] ]);
      test "a reduction whose value stores loops in its ranges' order"
        (fun () ->
          equal (array Dtypes.value) (int_values [ 12123434 ])
            (List.hd
               (effects_of (reduce_order ~call:false)
                  [ (2, int_values [ 1; 2; 3; 4 ]) ]
                  [ 1 ])));
      test "a reduction over a call loops in its ranges' order" (fun () ->
          equal (array Dtypes.value) (int_values [ 12123434 ])
            (List.hd
               (effects_of ~on:host_clang (reduce_order ~call:true)
                  [ (2, int_values [ 1; 2; 3; 4 ]) ]
                  [ 1 ])));
      test "an end's loops nest by axis, whatever order it lists them in"
        (writes loop_order [ (1, int_values [ 1; 2; 3; 4 ]) ] [ [ 1324 ] ]);
      test "a merged range shrinks once"
        (writes merge_then_shrink [] [ [ 1; 1; 1; 1; 0; 0; 0; 0 ] ]);
      test "an unguarded store keeps its range's steps"
        (writes (ungated_store ~gated:false) [] [ [ 3 ]; [ 1; 1; 0; 0 ] ]);
      test "a store guarded otherwise keeps its range's steps"
        (writes (ungated_store ~gated:true) [] [ [ 3 ]; [ 1; 1; 0; 0 ] ]);
      test "rows stored through a reshape of a guarded index are guarded"
        (writes gated_rows []
           [ [ 10; 10; 10; 10; 0; 0; 0; 0; 10; 10; 10; 10; 0; 0; 0; 0 ] ]);
      test "elements stored through a reshape of a guarded index are guarded"
        (writes gated_elements []
           [ [ 7; 0; 0; 0; 7; 0; 0; 0; 7; 0; 0; 0; 7; 0; 0; 0 ] ]);
      test "a guard past a variable end shrinks to the end"
        (writes
           ~vars:[ ("n", 2) ]
           symbolic_end []
           [ [ 1; 1; 0; 0; 0; 0; 0; 0 ] ]);
      test "code in the target's language beside a store runs at each step"
        (writes ~on:host_clang group_custom []
           [ [ 1; 1; 1; 1 ]; [ 1; 1; 1; 1 ] ]);
      test
        "code in the target's language in an optimised kernel runs at each step"
        (writes ~on:host_clang optimised_custom []
           [ List.init 16 (fun _ -> 1); List.init 16 (fun _ -> 1) ]);
      test "code in the target's language in a collapsed sum runs at each step"
        (writes ~on:host_clang collapse_custom [] [ [ 1; 1; 1; 1 ]; [ 1 ] ]);
      test "code in the target's language keeps its range's steps"
        (writes ~on:host_clang shrink_custom [] [ [ 3 ]; [ 0; 1; 0; 0 ] ]);
      test "a call keeps its range's steps" (fun () ->
          equal (array Dtypes.value) (int_values [ 2 ])
            (List.hd (effects_of ~on:host_clang shrink_call [] [ 0 ])));
      test "a call in a collapsed sum runs at each step"
        (writes ~on:host_clang collapse_call [] [ [ 1; 2; 2; 3 ]; [ 1 ] ]);
      cases "a copy reads the copy ended before it"
        ~id:(fun (axis_type, shared) ->
          Printf.sprintf "%s range%s"
            (Ops.Axis_type.letter axis_type)
            (if shared then ", shared" else "s"))
        [
          (Ops.Axis_type.Upcast, false);
          (Upcast, true);
          (Loop, false);
          (Loop, true);
        ]
        (fun c ->
          writes (chained_copies c)
            [ (1, int_values [ 1; 2; 3; 4; 5; 6; 7; 8 ]) ]
            [ [ 2; 4; 6; 8; 10; 12; 14; 16 ] ]
            ());
      test
        "a copy that reads an end of its range along another range runs that \
         end once"
        (writes crossed_ends
           [ (1, int_values [ 1; 2; 3; 4; 5; 6; 7; 8 ]) ]
           [ [ 3; 7; 11; 15 ]; [ 1; 2; 3; 4; 5; 6; 7; 8 ]; [ 8 ] ]);
      cases "a store less a sum along one of its ranges reads the other's own"
        ~id:(function `L, _ -> "along the outer" | `M, _ -> "along the inner")
        [
          (`L, [ -15; -18; -13; -16; -11; -14; -9; -12 ]);
          (`M, [ -2; -1; -4; -3; -6; -5; -8; -7 ]);
        ]
        (fun (along, expected) ->
          writes (less_sum along)
            [ (1, int_values [ 1; 2; 3; 4; 5; 6; 7; 8 ]) ]
            [ expected ] ());
      cases "a store whose value waits on a store is not merged with it"
        ~id:(fun (name, _, _) -> name)
        coalesced_stores
        (fun (_, stores, expected) ->
          writes (behind_coalesced stores)
            [ (0, int_values [ 0; 0; 5; 0 ]) ]
            [ expected ] ());
    ]

(* Calls, custom code and stores on CUDA

   A GPU runs a kernel in every thread, each at its point of the kernel's thread
   axes. A call, or code in the target's language, runs once for each point of
   the axes its sources read, and a store once for each point of the ranges that
   hold it, so neither must be repeated across the threads of an axis it does
   not read. *)

(* [n[0] += 1], atomic so that each run counts whatever threads run it at once:
   by code, or by a call of a body of that code. *)
let counted o n =
  let incr n = custom_code "atomicAdd({0}, 1);" [ first_cell n ] in
  match o with
  | Op.Call ->
      let p = int_param ~name:"p" 0 1 in
      Ops.call (named "incr" (Ops.sink [ incr p ])) [ first_cell n ]
  | _ -> incr n

(* [out[i] = a[i] + 1] over 64 [i], beside [n[0] += 1] ({!counted}). *)
let counted_beside_rows o () =
  let out = int_param ~name:"out" 0 64
  and a = int_param ~name:"A" 1 64
  and n = int_param ~name:"n" 2 1 in
  let i = Ops.range ~axis_type:Weak (Int 64) [ 0 ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"counted_beside_rows" ())
    [
      Ops.end_ (Ops.store (element out i) Ops.O.(element a i + i32 1)) [ i ];
      counted o n;
    ]

(* [out[0] = sum over r of a[r]] over 4096 [r], beside [n[0] += 1]
   ({!counted}). *)
let counted_beside_sum o () =
  let out = int_param ~name:"out" 0 1
  and a = int_param ~name:"A" 1 4096
  and n = int_param ~name:"n" 2 1 in
  let r = Ops.range ~axis_type:Weak (Int 4096) [ 0 ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"counted_beside_sum" ())
    [
      Ops.store (first_cell out) (Ops.reduce (element a r) Op.Add [ r ]);
      counted o n;
    ]

(* [out[i] = a[i] + 1] over [workgroup_rows] [i], beside the plain store [n[0] =
   n[0] + 1], which no range holds: it runs once. [workgroup_rows] makes more
   workgroups than the GPU holds at once, so that a repeated store reads
   another's write. *)
let workgroup_rows = 1 lsl 20

let stored_beside_rows () =
  let out = int_param ~name:"out" 0 workgroup_rows
  and a = int_param ~name:"A" 1 workgroup_rows
  and n = int_param ~name:"n" 2 1 in
  let i = Ops.range ~axis_type:Weak (Int workgroup_rows) [ 0 ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"stored_beside_rows" ())
    [
      Ops.end_ (Ops.store (element out i) Ops.O.(element a i + i32 1)) [ i ];
      Ops.store (first_cell n) Ops.O.(first_cell n + i32 1);
    ]

(* [out[i] = a[i] + 1] and, where [i = 5], [n[0] = 7] over [workgroup_rows] [i]:
   the index of [n] is valid where [i = 5], so it reads [i], and that point
   writes it. *)
let gated_beside_rows () =
  let out = int_param ~name:"out" 0 workgroup_rows
  and a = int_param ~name:"A" 1 workgroup_rows
  and n = int_param ~name:"n" 2 1 in
  let i = Ops.range ~axis_type:Weak (Int workgroup_rows) [ 0 ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"gated_beside_rows" ())
    [
      Ops.end_
        (Ops.group
           [
             Ops.store (element out i) Ops.O.(element a i + i32 1);
             Ops.store
               (element n (Shape.valid (Ops.int 0) (Ops.eq i (Ops.int 5))))
               (i32 7);
           ])
        [ i ];
    ]

(* [out[i] = a[i] + 1] over [workgroup_rows] [i], beside [n[r // 8] = n[r // 8]
   + 1] over a loop of 8 [r]: the index folds to [n[0]], which stays bound to
   [r] through its storage, so the store runs once a step, in one thread. *)
let pinned_beside_rows () =
  let out = int_param ~name:"out" 0 workgroup_rows
  and a = int_param ~name:"A" 1 workgroup_rows
  and n = int_param ~name:"n" 2 1 in
  let i = Ops.range ~axis_type:Weak (Int workgroup_rows) [ 0 ] in
  let r = Ops.range ~axis_type:Loop (Int 8) [ 1 ] in
  let cell = element n Ops.O.(r // Ops.int 8) in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"pinned_beside_rows" ())
    [
      Ops.end_ (Ops.store (element out i) Ops.O.(element a i + i32 1)) [ i ];
      Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r ];
    ]

(* The contents of slots 0 and 2 after one run of [k] on CUDA, optimised by the
   heuristic, slot 1 holding [a]. *)
let counted_on_cuda k a =
  let d, r = cuda_in_c () in
  let prg = compiled_for r (k ()) in
  let out = Run.on d prg [ (1, a) ] in
  [ List.assoc 0 out; List.assoc 2 out ]

(* The first eight cells of [cells] that do not hold [f i], the integer of cell
   [i], with what they hold: a failure names a few cells of a large buffer, not
   every one. *)
let cells_unlike f cells =
  let wrong = ref [] and found = ref 0 in
  Array.iteri
    (fun i v ->
      let holds =
        match v with
        | `Int z -> Bigint.equal z (Bigint.of_int (f i))
        | _ -> false
      in
      if (not holds) && !found < 8 then (
        found := !found + 1;
        wrong := (i, v) :: !wrong))
    cells;
  List.rev !wrong

let no_cells = list (pair int Dtypes.value)

let counted_once =
  let opaque_id o = Format.asprintf "%a" Op.pp o in
  group "calls, custom code and stores on CUDA"
    [
      cases "one beside stores across threads runs once" ~id:opaque_id
        [ Op.Call; Op.Native ] (fun o ->
          let a = List.init 64 Fun.id in
          equal
            (list (array Dtypes.value))
            [ int_values (List.map succ a); int_values [ 1 ] ]
            (counted_on_cuda (counted_beside_rows o) (int_values a)));
      cases "one beside a sum runs once" ~id:opaque_id [ Op.Call; Op.Native ]
        (fun o ->
          let a = List.init 4096 (fun x -> x mod 7) in
          equal
            (list (array Dtypes.value))
            [ int_values [ List.fold_left ( + ) 0 a ]; int_values [ 1 ] ]
            (counted_on_cuda (counted_beside_sum o) (int_values a)));
      test "a plain store beside stores across workgroups runs once" (fun () ->
          match
            counted_on_cuda stored_beside_rows (iota_values workgroup_rows)
          with
          | [ out; n ] ->
              equal (array Dtypes.value) ~msg:"n" (int_values [ 1 ]) n;
              equal no_cells ~msg:"out" [] (cells_unlike succ out)
          | _ -> assert false);
      test "a store whose folded index is bound to a loop runs once a step"
        (fun () ->
          match
            counted_on_cuda pinned_beside_rows (iota_values workgroup_rows)
          with
          | [ out; n ] ->
              equal (array Dtypes.value) ~msg:"n" (int_values [ 8 ]) n;
              equal no_cells ~msg:"out" [] (cells_unlike succ out)
          | _ -> assert false);
      test "a store valid at one point runs there" (fun () ->
          match
            counted_on_cuda gated_beside_rows (iota_values workgroup_rows)
          with
          | [ out; n ] ->
              equal (array Dtypes.value) ~msg:"n" (int_values [ 7 ]) n;
              equal no_cells ~msg:"out" [] (cells_unlike succ out)
          | _ -> assert false);
    ]

(* Calls and custom code beside host blocks

   A host program runs the blocks of its split loop at once, each running every
   effect of the kernel that does not depend on the loop. A loop splits only
   when every store to memory, call and piece of custom code depends on it. *)

(* Rows of a host kernel that splits into several blocks: [out[i] = a[i] + 1]
   over 2^17 int32s moves 2^20 bytes, which run as 4 blocks of 2^18 bytes, on
   any number of cores, so an effect run in every block counts 4. *)
let block_rows = 1 lsl 17

(* [n[cell] += 1], [cell] 0 by default, atomic so that it counts every run: by
   code, or by a call of a body of that code. *)
let counted_on_host ?(cell = Ops.int 0) o n =
  let incr x =
    custom_code "__atomic_fetch_add({0}, 1, __ATOMIC_RELAXED);" [ x ]
  in
  match o with
  | Op.Call ->
      let p = int_param ~name:"p" 0 1 in
      Ops.call
        (named "incr" (Ops.sink [ incr (first_cell p) ]))
        [ element n cell ]
  | _ -> incr (element n cell)

(* [out[i] = a[i] + 1] over [workgroup_rows] [i], beside [n[0] += 1]
   ({!counted_on_host}), which does not depend on [i]. *)
let counted_beside_blocks o () =
  let out = int_param ~name:"out" 0 block_rows
  and a = int_param ~name:"A" 1 block_rows
  and n = int_param ~name:"n" 2 1 in
  let i = Ops.range ~axis_type:Weak (Int block_rows) [ 0 ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"counted_beside_blocks" ())
    [
      Ops.end_ (Ops.store (element out i) Ops.O.(element a i + i32 1)) [ i ];
      counted_on_host o n;
    ]

(* [out[i] = a[i] + 1] and [n[i] += 1] by code, over [block_rows] [i]: the code
   depends on [i]. *)
let counted_in_blocks () =
  let out = int_param ~name:"out" 0 block_rows
  and a = int_param ~name:"A" 1 block_rows
  and n = int_param ~name:"n" 2 block_rows in
  let i = Ops.range ~axis_type:Weak (Int block_rows) [ 0 ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"counted_in_blocks" ())
    [
      Ops.end_
        (Ops.group
           [
             Ops.store (element out i) Ops.O.(element a i + i32 1);
             custom_code "{0}[0] += 1;" [ element n i ];
           ])
        [ i ];
    ]

(* [n[i] += 1] over [block_rows] [i] ({!counted_on_host}), the kernel's only
   effect, which depends on [i]. *)
let counted_alone o () =
  let n = int_param ~name:"n" 0 block_rows in
  let i = Ops.range ~axis_type:Weak (Int block_rows) [ 0 ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"counted_alone" ())
    [ Ops.end_ (counted_on_host ~cell:i o n) [ i ] ]

let host_split k =
  Option.map
    (fun (s : Ops.split) -> s.iterations)
    (kernel_info
       (Ops.nth (Codegen.to_program (k ()) (Lazy.force host_clang)) 0))
      .split

let counted_beside_host_blocks =
  let opaque_id o = Format.asprintf "%a" Op.pp o in
  group "calls and custom code beside host blocks"
    [
      cases "a loop beside one that does not depend on it does not split"
        ~id:opaque_id [ Op.Call; Op.Native ] (fun o ->
          equal (option sint) None (host_split (counted_beside_blocks o)));
      cases "one beside a loop runs once" ~id:opaque_id [ Op.Call; Op.Native ]
        (fun o ->
          let k = counted_beside_blocks o in
          match
            effects_of ~on:host_clang k [ (1, iota_values block_rows) ] [ 0; 2 ]
          with
          | [ out; n ] ->
              equal (array Dtypes.value) ~msg:"n" (int_values [ 1 ]) n;
              equal no_cells ~msg:"out" [] (cells_unlike succ out)
          | _ -> assert false);
      cases "a loop that one depends on splits, beside no store" ~id:opaque_id
        [ Op.Call; Op.Native ] (fun o ->
          let k = counted_alone o in
          equal (option sint) (Some (Int block_rows)) (host_split k);
          equal no_cells []
            (cells_unlike
               (fun _ -> 1)
               (List.hd (effects_of ~on:host_clang k [] [ 0 ]))));
      test "a loop that code depends on splits" (fun () ->
          equal (option sint) (Some (Int block_rows))
            (host_split counted_in_blocks);
          match
            effects_of ~on:host_clang counted_in_blocks
              [ (1, iota_values block_rows) ]
              [ 0; 2 ]
          with
          | [ out; n ] ->
              equal no_cells ~msg:"n" [] (cells_unlike (fun _ -> 1) n);
              equal no_cells ~msg:"out" [] (cells_unlike succ out)
          | _ -> assert false);
    ]

(* Weak ranges

   A weak range is its builder's promise that two points of the kernel whose
   values of it differ never meet at a cell of global or workgroup memory that
   one of them writes. A store that names fewer cells than it has points along
   its weak ranges, its validity and gate free of them, breaks it where tolk
   sees: the kernel is refused before any optimisation, on every target. The
   same store along a serial loop counts each step, whatever the optimisations
   make of the kernel's other ranges. *)

let upcast axis amount =
  Opt.Split { axis; amount; target = Upcast; top = false }

let weak_kernel ?opts l =
  Ops.sink ~kernel:(Ops.kernel_info ?opts_to_apply:opts ()) l

let not_weak f = raises_match (Exn.invalid_arg ~sub:"must not be Weak") f

(* Whether lowering [k ()] for the host raises that a range must not be weak. *)
let refused k () = not_weak (fun () -> ignore (effects_of k [] [ 0 ]))

(* [C[r // 8] += 1] over [r < 16] of [axis_type]: each cell counts 8 steps. *)
let quotient_counter ?opts axis_type () =
  let r = Ops.range ~axis_type (Int 16) [ 0 ] in
  let cell = element (int_param ~name:"C" 0 2) Ops.O.(r // int 8) in
  weak_kernel ?opts [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r ] ]

(* [C[r + s] += 1] over [r, s < 4] of [axis_type]. *)
let sum_counter ?opts axis_type () =
  let r = Ops.range ~axis_type (Int 4) [ 0 ]
  and s = Ops.range ~axis_type (Int 4) [ 1 ] in
  let cell = element (int_param ~name:"C" 0 7) Ops.O.(r + s) in
  weak_kernel ?opts [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r; s ] ]

(* [C[r // 8] += 1] over a weak [r < 8]: the index is [C[0]] before any
   optimisation, the store bound to [r] through its storage. *)
let folded_counter () =
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let cell = element (int_param ~name:"C" 0 1) Ops.O.(r // int 8) in
  weak_kernel [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r ] ]

(* [O[r + 2s] = 1] over a weak [r < n] and a weak [s < 4 - n], [n] from 1 to 3:
   at each [n], distinct cells. *)
let shared_variable () =
  let n = bounded_var "n" 3 in
  let r = Ops.range ~axis_type:Weak (Sym n) [ 0 ]
  and s = Ops.range ~axis_type:Weak (Sym Ops.O.(int 4 - n)) [ 1 ] in
  let o = int_param ~name:"O" 0 5 in
  weak_kernel
    [
      Ops.end_ (Ops.store (element o Ops.O.(r + (s * int 2))) (i32 1)) [ r; s ];
    ]

(* [O[j] = r] over a weak [r < 2] and a weak [j] of no trip: nothing runs. *)
let no_trip () =
  let r = Ops.range ~axis_type:Weak (Int 2) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 0) [ 1 ] in
  let o = int_param ~name:"O" 0 1 in
  weak_kernel [ Ops.end_ (Ops.store (element o j) (Ops.cast r Int32)) [ r; j ] ]

(* [C[0] += 1] ordered after a weak [r < 8]. *)
let counter_after () =
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let cell = first_cell (Ops.after (int_param ~name:"C" 0 1) [ r ]) in
  weak_kernel [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r ] ]

(* [O[cell r] = value r] over a weak [r < 16], [O] of [n] cells. *)
let weak_store n cell value () =
  let r = Ops.range ~axis_type:Weak (Int 16) [ 0 ] in
  let o = int_param ~name:"O" 0 n in
  weak_kernel [ Ops.end_ (Ops.store (element o (cell r)) (value r)) [ r ] ]

(* [C[16 (r // 8)] += 1] over a weak [r < 16]: two cells, 16 apart. *)
let strided_counter () =
  let r = Ops.range ~axis_type:Weak (Int 16) [ 0 ] in
  let cell = element (int_param ~name:"C" 0 17) Ops.O.(int 16 * (r // int 8)) in
  weak_kernel [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r ] ]

(* [O[2i + 2j] = 1] over weak [i, j < 4]: each range alone names 4 cells, both
   together 7 for 16 points. *)
let even_sum () =
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
  let o = int_param ~name:"O" 0 16 in
  let cell = Ops.O.((i * int 2) + (j * int 2)) in
  weak_kernel [ Ops.end_ (Ops.store (element o cell) (i32 1)) [ i; j ] ]

(* [L[t] = A[8g + t]; O[8g + t] = L[7 - t]] over a weak [g < 4] and a local [t <
   8], [L] workgroup memory: every point of [g] writes [L]. *)
let staged_under_weak ?opts () =
  let a = int_param ~name:"A" 1 32 and o = int_param ~name:"O" 0 32 in
  let l = Shape.placeholder ~slot:2 ~addrspace:Local [ 8 ] Int32 in
  let g = Ops.range ~axis_type:Weak (Int 4) [ 0 ]
  and t = Ops.range ~axis_type:Local (Int 8) [ 1 ] in
  let row x = Ops.O.((g * int 8) + x) in
  let w = Ops.store (element l t) (Ops.load (element a (row t)) []) in
  let back = Ops.load (element (Ops.after l [ w ]) Ops.O.(int 7 - t)) [] in
  weak_kernel ?opts [ Ops.end_ (Ops.store (element o (row t)) back) [ g; t ] ]

(* [O[i(i + 1) / 2 + j] = 1] over weak [i < 4] and [j < i + 1]: ten points, ten
   cells. *)
let packed_triangle () =
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Sym Ops.O.(i + int 1)) [ 1 ] in
  let o = int_param ~name:"O" 0 10 in
  let cell = Ops.O.((i * (i + int 1) // int 2) + j) in
  weak_kernel [ Ops.end_ (Ops.store (element o cell) (i32 1)) [ i; j ] ]

(* [O[0] = r] at the one point [r = 2] of a weak [r < 4], by the store's gate or
   by its index's validity. *)
let stored_at_two ?opts ~gate () =
  let r = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let o = int_param ~name:"O" 0 1 in
  let two = Ops.eq r (Ops.int 2) in
  let store =
    if gate then Ops.store ~gate:two (first_cell o) (Ops.cast r Int32)
    else Ops.store (element o (Shape.valid (Ops.int 0) two)) (Ops.cast r Int32)
  in
  weak_kernel ?opts [ Ops.end_ store [ r ] ]

(* [O[j % 4] = j] over a weak [j < X[0]]. *)
let loaded_bound () =
  let x = int_param ~name:"X" 1 1 and o = int_param ~name:"O" 0 4 in
  let j =
    Ops.range ~axis_type:Weak ~dtype:Int32
      (Sym (Ops.load (first_cell x) []))
      [ 0 ]
  in
  weak_kernel
    [
      Ops.end_
        (Ops.store (element o Ops.O.(j % int 4)) (Ops.cast j Int32))
        [ j ];
    ]

(* [O[r] = r] over a weak [r < n], [n <= 8]. *)
let variable_bound () =
  let r = Ops.range ~axis_type:Weak (Sym (bounded_var "n" 8)) [ 0 ] in
  let o = int_param ~name:"O" 0 8 in
  weak_kernel [ Ops.end_ (Ops.store (element o r) (Ops.cast r Int32)) [ r ] ]

(* [O[I[r]] = V[r]] over a weak [r < 8]: cells that memory names, distinct when
   [I] is a permutation, as rune's scatter writes them. *)
let scattered () =
  let o = int_param ~name:"O" 0 8
  and idx = int_param ~name:"I" 1 8
  and v = int_param ~name:"V" 2 8 in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let cell = Ops.cast (Ops.load (element idx r) []) Weak_int in
  weak_kernel
    [ Ops.end_ (Ops.store (element o cell) (Ops.load (element v r) [])) [ r ] ]

(* [C[i] += 1] over a weak [i < 2] and a weak [j < 4(i + 1)], [j] upcast by
   4. *)
let row_counted_trips () =
  let i = Ops.range ~axis_type:Weak (Int 2) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Sym Ops.O.(int 4 * (i + int 1))) [ 1 ] in
  let cell = element (int_param ~name:"C" 0 2) i in
  weak_kernel
    ~opts:[ upcast 1 4 ]
    [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ i; j ] ]

(* [C[0] += 1] over a serial [r < 6], valid where [r <> 3] if [gated], padded to
   [8]. *)
let padded_counter ~gated () =
  let r = effect_loop 6 0 in
  let c = Ops.after (int_param ~name:"C" 0 1) [ r ] in
  let cell =
    if gated then element c (Shape.valid (Ops.int 0) Ops.O.(r <> int 3))
    else first_cell c
  in
  weak_kernel
    ~opts:[ Opt.Padto { axis = 0; amount = 8 } ]
    [ Ops.end_ (Ops.store cell Ops.O.(cell + i32 1)) [ r ] ]

(* [O[0] = max over j < 6 of A[j]], a register accumulating it along a serial
   [j] padded to 8. *)
let padded_maximum () =
  let a = int_param ~name:"A" 1 6 and o = int_param ~name:"O" 0 1 in
  let acc = Shape.placeholder ~slot:2 ~addrspace:Reg [ 1 ] Int32 in
  let j = effect_loop 6 0 in
  let init = Ops.store (first_cell acc) (i32 (-1000)) in
  let acc_j = Ops.after acc [ init; j ] in
  let step =
    Ops.store (first_cell acc_j)
      (Ops.maximum (Ops.load (first_cell acc_j) []) (Ops.load (element a j) []))
  in
  let total =
    Ops.load (first_cell (Ops.after acc [ Ops.end_ step [ j ] ])) []
  in
  weak_kernel
    ~opts:[ Opt.Padto { axis = 0; amount = 8 } ]
    [ Ops.store (first_cell o) total ]

(* The contents of slot 0 after one run of [k ()] on CUDA. *)
let on_cuda_slot0 k =
  let d, r = on_cuda () in
  List.assoc 0 (Run.on d (compiled_for r (k ())) [])

let weak_ranges =
  group "weak ranges"
    [
      cases "C[r // 8] += 1 over a weak r < 16 is refused" ~id:fst
        [
          ("on lanes", refused (quotient_counter ~opts:[ upcast 0 4 ] Weak));
          ("in host blocks", refused (quotient_counter ~opts:[] Weak));
          ( "on threads",
            fun () ->
              not_weak (fun () ->
                  Codegen.to_program (quotient_counter Weak ()) sm_89) );
        ]
        (fun (_, run) -> run ());
      test "C[r // 8] += 1 over a serial r < 16 counts 8 a cell"
        (writes (quotient_counter Loop) [] [ [ 8; 8 ] ]);
      test "C[r // 8] += 1 over a serial r < 16 counts 8 a cell on CUDA"
        (fun () ->
          equal (array Dtypes.value)
            (int_values [ 8; 8 ])
            (on_cuda_slot0 (quotient_counter Loop)));
      test "C[r + s] += 1 over weak r and s is refused, unoptimised"
        (refused (sum_counter ~opts:[] Weak));
      test "C[r + s] += 1 over weak r and s is refused"
        (refused (sum_counter Weak));
      test "C[r + s] += 1 over serial r and s counts each sum"
        (writes (sum_counter Loop) [] [ [ 1; 2; 3; 4; 3; 2; 1 ] ]);
      test "C[0] += 1 after a weak r is refused" (refused counter_after);
      test "C[r // 8] += 1 over a weak r < 8, an index that folds, is refused"
        (refused folded_counter);
      test "O[0] = r over a weak r is refused"
        (refused
           (weak_store 1 (fun _ -> Ops.int 0) (fun r -> Ops.cast r Int32)));
      test "O[r // 8] = 5 over a weak r < 16, one value a cell, is refused"
        (refused (weak_store 2 (fun r -> Ops.O.(r // int 8)) (fun _ -> i32 5)));
      test "C[16 (r // 8)] += 1 over a weak r < 16 is refused"
        (refused strided_counter);
      test "O[2i + 2j] = 1 over weak i and j is refused" (refused even_sum);
      test "workgroup memory staged under a weak range is refused" (fun () ->
          not_weak (fun () ->
              Codegen.full_rewrite_to_sink (staged_under_weak ~opts:[] ()) sm_89));
      test "a packed triangle of weak ranges writes each cell once"
        (writes packed_triangle [] [ List.init 10 (fun _ -> 1) ]);
      test "a store gated to one point of a weak range is not refused"
        (fun () ->
          ignore
            (Postrange.apply_opts ~hand_coded:Fun.id
               (stored_at_two ~opts:[] ~gate:true ())
               (Lazy.force host)));
      test "a store valid at one point of a weak range runs there"
        (writes (stored_at_two ~gate:false) [] [ [ 2 ] ]);
      test "a store valid at one point of a weak range upcast by 4 runs there"
        (writes (stored_at_two ~opts:[ upcast 0 4 ] ~gate:false) [] [ [ 2 ] ]);
      test "a weak range of a loaded bound is not refused"
        (writes loaded_bound [ (1, int_values [ 3 ]) ] [ [ 0; 1; 2; 0 ] ]);
      test "a weak range of a variable bound is not refused"
        (writes
           ~vars:[ ("n", 5) ]
           variable_bound []
           [ [ 0; 1; 2; 3; 4; 0; 0; 0 ] ]);
      test "weak ranges whose bounds share a variable are not refused"
        (writes ~vars:[ ("n", 2) ] shared_variable [] [ [ 1; 1; 1; 1; 0 ] ]);
      test "a store in a range of no trip is not refused"
        (writes no_trip [] [ [ 0 ] ]);
      test "a scatter to distinct cells that memory names is not refused"
        (writes scattered
           [
             (1, int_values [ 3; 0; 7; 1; 6; 2; 5; 4 ]);
             (2, int_values [ 10; 11; 12; 13; 14; 15; 16; 17 ]);
           ]
           [ [ 11; 13; 15; 10; 17; 16; 14; 12 ] ]);
      test "a range whose trips another range bounds takes no lanes" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"known at launch") (fun () ->
              ignore (effects_of row_counted_trips [] [ 0 ])));
      test "a serial counter padded from 6 steps to 8 counts 6"
        (writes (padded_counter ~gated:false) [] [ [ 6 ] ]);
      test "a serial counter valid where r <> 3, padded from 6 to 8, counts 5"
        (writes (padded_counter ~gated:true) [] [ [ 5 ] ]);
      test "a register maximum padded from 6 steps to 8 ignores the padding"
        (writes padded_maximum
           [ (1, int_values [ -5; -3; -7; -2; -9; -4 ]) ]
           [ [ -2 ] ]);
    ]

(* Lanes and threads

   Lanes of a range run in one thread and share its registers: a range takes no
   lanes when a register store, or the condition of a loop inside it, depends on
   it in data. Threads each have their own registers, but run unordered with the
   code outside the range: a weak range stays serial on a GPU when that code
   shares storage with its steps. *)

let reg slot n = Shape.placeholder ~slot ~addrspace:Reg [ n ] Int32
let local axis amount = Opt.Split { axis; amount; target = Local; top = false }
let no_lanes f = raises_match (Exn.invalid_arg ~sub:"takes no lanes") f
let iota n = [ (1, int_values (List.init n Fun.id)) ]

(* [R[cell r] = A[r] + 1; D[r] = R[cell r]] over a weak [r < 8], [R] a register
   of [n] cells that each step uses as scratch. *)
let scratch ?(n = 1) cell opts () =
  let a = int_param ~name:"A" 1 8 and d = int_param ~name:"D" 0 8 in
  let rg = reg 2 n in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let set = Ops.store (element rg (cell r)) Ops.O.(element a r + i32 1) in
  let got = Ops.load (element (Ops.after rg [ set ]) (cell r)) [] in
  weak_kernel ~opts [ Ops.end_ (Ops.store (element d r) got) [ r ] ]

let scratch_zero = scratch (fun _ -> Ops.int 0)
let scratch_quarter = scratch ~n:2 (fun r -> Ops.O.(r // int 4))

(* [R[2x + y] = A[4x + y]; D[4x + y] = R[2x + y]] over weak [x < 2] and [y < 4]:
   two points of one step meet at a cell of [R]. *)
let scratch_two opts () =
  let a = int_param ~name:"A" 1 8 and d = int_param ~name:"D" 0 8 in
  let rg = reg 2 8 in
  let x = Ops.range ~axis_type:Weak (Int 2) [ 0 ]
  and y = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
  let cell = Ops.O.((x * int 2) + y) and flat = Ops.O.((x * int 4) + y) in
  let set = Ops.store (element rg cell) (element a flat) in
  let got = Ops.load (element (Ops.after rg [ set ]) cell) [] in
  weak_kernel ~opts [ Ops.end_ (Ops.store (element d flat) got) [ x; y ] ]

(* [R[r] = A[r]; R[r + 1] = 100; D[r] = R[r]] over a weak [r < 8]. *)
let scratch_next opts () =
  let a = int_param ~name:"A" 1 8 and d = int_param ~name:"D" 0 8 in
  let rg = reg 2 9 in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let s1 = Ops.store (element rg r) (element a r) in
  let s2 =
    Ops.store (element (Ops.after rg [ s1 ]) Ops.O.(r + int 1)) (i32 100)
  in
  let got = Ops.load (element (Ops.after rg [ s1; s2 ]) r) [] in
  weak_kernel ~opts [ Ops.end_ (Ops.store (element d r) got) [ r ] ]

(* Each step of a weak [r < 8] fills a register table [T[j] = j] over a serial
   [j < 8], then [S[0] = T[r]] and [D[r] = S[0]]: the cells of [S] hold the same
   value at every step, but the load from [T] does not. *)
let register_table opts () =
  let d = int_param ~name:"D" 0 8 in
  let t = reg 2 8 and s = reg 3 1 in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] and j = loop 8 1 in
  let tr = Ops.after t [ r ] in
  let fill = Ops.end_ (Ops.store (element tr j) (Ops.cast j Int32)) [ j ] in
  let sr = Ops.after s [ r ] in
  let set =
    Ops.store (first_cell sr) (Ops.load (element (Ops.after tr [ fill ]) r) [])
  in
  let got = Ops.load (first_cell (Ops.after sr [ set ])) [] in
  weak_kernel ~opts [ Ops.end_ (Ops.store (element d r) got) [ r ] ]

(* Each step of a weak [r < 4] resets a register counter and counts while [count
   < bound r t], [t] a register table [T[e] = e + 1] the step fills, then [C[r]
   = A[r] + count]. *)
let counter bound opts () =
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 4 in
  let cnt = reg 2 1 and t = reg 3 4 in
  let r = Ops.range ~axis_type:Weak (Int 4) [ 0 ] and l = Ops.loop 1 in
  let tr = Ops.after t [ r ] in
  let fills =
    List.init 4 (fun e -> Ops.store (element tr (Ops.int e)) (i32 (e + 1)))
  in
  let tw = Ops.after tr fills in
  let cnt_r = Ops.after cnt [ r ] in
  let reset = Ops.store (first_cell cnt_r) (i32 0) in
  let cnt1 = Ops.after cnt_r [ reset ] in
  let next = Ops.O.(Ops.load (first_cell (Ops.after cnt1 [ l ])) [] + i32 1) in
  let step =
    Ops.backedge
      (Ops.store (first_cell cnt1) next)
      ~loop:l
      ~cond:Ops.O.(next < bound r tw)
  in
  let count = Ops.load (first_cell (Ops.after cnt1 [ step ])) [] in
  weak_kernel ~opts
    [ Ops.end_ (Ops.store (element c r) Ops.O.(element a r + count)) [ r ] ]

let to_three = counter (fun _ _ -> i32 3)
let to_step = counter (fun r _ -> Ops.O.(Ops.cast r Int32 + i32 1))
let to_table = counter (fun r t -> Ops.load (element t r) [])

(* Each step of a weak [r < 8] fills a register table [T[j] = j + 1] over a
   serial [j < 2], then [S[0] = T[1]] through an index valid where [r < 4],
   which reads 0 elsewhere, then [D[r] = S[0]]. *)
let valid_where_low_load opts () =
  let d = int_param ~name:"D" 0 8 in
  let t = reg 2 2 and s = reg 3 1 in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] and j = loop 2 1 in
  let tr = Ops.after t [ r ] in
  let fill =
    Ops.end_ (Ops.store (element tr j) Ops.O.(Ops.cast j Int32 + i32 1)) [ j ]
  in
  let low = Ops.O.(r < int 4) in
  let cell = element (Ops.after tr [ fill ]) (Shape.valid (Ops.int 1) low) in
  let sr = Ops.after s [ r ] in
  let set = Ops.store (first_cell sr) (Ops.load cell []) in
  let got = Ops.load (first_cell (Ops.after sr [ set ])) [] in
  weak_kernel ~opts [ Ops.end_ (Ops.store (element d r) got) [ r ] ]

(* [R[0] = 5] through an index valid where [r < 4], at each step of a weak [r <
   8], then [D[r] = R[0]] there: the store's validity alone reads [r]. *)
let valid_where_low opts () =
  let d = int_param ~name:"D" 0 8 in
  let rg = reg 2 1 in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let low = Ops.O.(r < int 4) in
  let valid u = Shape.valid u low in
  let set =
    Ops.store (element (Ops.after rg [ r ]) (valid (Ops.int 0))) (i32 5)
  in
  let got = Ops.load (first_cell (Ops.after rg [ set ])) [] in
  weak_kernel ~opts [ Ops.end_ (Ops.store (element d (valid r)) got) [ r ] ]

(* [S[0] = 5] at each step of a weak [r < 8], then [R[0] = S[0] + 1] and [D[r] =
   R[0] + A[r]]. *)
let through_other opts () =
  let a = int_param ~name:"A" 1 8 and d = int_param ~name:"D" 0 8 in
  let s = reg 2 1 and rg = reg 3 1 in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let ss = Ops.store (first_cell (Ops.after s [ r ])) (i32 5) in
  let set =
    Ops.store (first_cell rg)
      Ops.O.(Ops.load (first_cell (Ops.after s [ ss ])) [] + i32 1)
  in
  let got = Ops.load (first_cell (Ops.after rg [ set ])) [] in
  weak_kernel ~opts
    [ Ops.end_ (Ops.store (element d r) Ops.O.(got + element a r)) [ r ] ]

(* [G[r] = r], then [R[0] = 5] ordered after it, then [D[r] = R[0] + A[r]] over
   a weak [r < 8]: the register store follows [r] in order only. *)
let ordered_after opts () =
  let d = int_param ~name:"D" 0 8 and g = int_param ~name:"G" 2 8 in
  let a = int_param ~name:"A" 1 8 in
  let rg = reg 3 1 in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let gs = Ops.store (element g r) (Ops.cast r Int32) in
  let set = Ops.store (first_cell (Ops.after rg [ gs ])) (i32 5) in
  let got = Ops.load (first_cell (Ops.after rg [ set ])) [] in
  weak_kernel ~opts
    [ Ops.end_ (Ops.store (element d r) Ops.O.(got + element a r)) [ r ] ]

(* [R[0] = A[8i]] at each step of a weak [i < 4], then [C[i] = R[0] + sum_j A[8i
   + j]] over a reduce [j < 8], tinygrad's [reg_placeholder_then_reduce]. *)
let then_reduce opts () =
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 32 in
  let rg = reg 2 1 in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 8) [ 1 ] in
  let ri = Ops.after rg [ i ] in
  let set = Ops.store (first_cell ri) (element a Ops.O.(i * int 8)) in
  let sum = Ops.reduce (element a Ops.O.((i * int 8) + j)) Op.Add [ j ] in
  let got = Ops.load (first_cell (Ops.after ri [ set ])) [] in
  weak_kernel ~opts
    [ Ops.end_ (Ops.store (element c i) Ops.O.(sum + got)) [ i ] ]

(* [R[0] = sum_j A[8i + j]] at each step of a weak [i < 4], over a reduce [j <
   8], then [C[i] = R[0]]. *)
let reduced_into opts () =
  let c = int_param ~name:"C" 0 4 and a = int_param ~name:"A" 1 32 in
  let rg = reg 2 1 in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 8) [ 1 ] in
  let ri = Ops.after rg [ i ] in
  let sum = Ops.reduce (element a Ops.O.((i * int 8) + j)) Op.Add [ j ] in
  let set = Ops.store (first_cell ri) sum in
  let got = Ops.load (first_cell (Ops.after ri [ set ])) [] in
  weak_kernel ~opts [ Ops.end_ (Ops.store (element c i) got) [ i ] ]

(* [G[r] = A[r]] over a weak [r < n], then [D[0] = G[n - 1]]. *)
let read_after ?opts n () =
  let d = int_param ~name:"D" 0 1 and a = int_param ~name:"A" 1 n in
  let g = int_param ~name:"G" 2 n in
  let r = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let e = Ops.end_ (Ops.store (element g r) (element a r)) [ r ] in
  weak_kernel ?opts
    [
      e;
      Ops.store (first_cell d) (element (Ops.after g [ e ]) (Ops.int (n - 1)));
    ]

(* [R[0] = A[r]] over a weak [r < 8], then [D[0] = R[0]]. *)
let live_out ?opts () =
  let d = int_param ~name:"D" 0 1 and a = int_param ~name:"A" 1 8 in
  let rg = reg 2 1 in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let e = Ops.end_ (Ops.store (first_cell rg) (element a r)) [ r ] in
  weak_kernel ?opts
    [
      e;
      Ops.store (first_cell d) (Ops.load (first_cell (Ops.after rg [ e ])) []);
    ]

(* [G[0] = 5] before a weak [r < n], then [D[r] = G[0] + A[r]]. *)
let written_before ?opts n () =
  let d = int_param ~name:"D" 0 n and a = int_param ~name:"A" 1 n in
  let g = int_param ~name:"G" 2 1 in
  let r = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let set = Ops.store (first_cell g) (i32 5) in
  let v = Ops.O.(first_cell (Ops.after g [ set ]) + element a r) in
  weak_kernel ?opts [ Ops.end_ (Ops.store (element d r) v) [ r ] ]

(* The call of [p[0] = q[0]] on [dst] and [src]: it writes [dst] only. *)
let copy_call dst src =
  let p = int_param ~name:"p" 0 1 and q = int_param ~name:"q" 1 1 in
  Ops.call
    (named "copy" (Ops.sink [ Ops.store (first_cell p) (first_cell q) ]))
    [ dst; src ]

(* [G[r] = A[r]] by [write] over a weak [r < n], then [D[0] = G[n - 1]]. *)
let effect_then_read write ?opts n () =
  let d = int_param ~name:"D" 0 1 and a = int_param ~name:"A" 1 n in
  let g = int_param ~name:"G" 2 n in
  let r = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let e = Ops.end_ (write (element g r) (element a r)) [ r ] in
  weak_kernel ?opts
    [
      e;
      Ops.store (first_cell d) (element (Ops.after g [ e ]) (Ops.int (n - 1)));
    ]

let by_call = effect_then_read copy_call

let by_code =
  effect_then_read (fun g a -> custom_code "{0}[0] = {1}[0];" [ g; a ])

(* [O[r] = A[r]] by a call over a weak [r < 8], then [D[0] = A[0]]: the call
   only reads [A]. *)
let call_beside_read ?opts () =
  let d = int_param ~name:"D" 0 1 and a = int_param ~name:"A" 1 8 in
  let o = int_param ~name:"O" 2 8 in
  let r = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  weak_kernel ?opts
    [
      Ops.end_ (copy_call (element o r) (element a r)) [ r ];
      Ops.store (first_cell d) (first_cell a);
    ]

(* Over a weak [l < 64], a loop whose trip adds 1 to the row [X[256 l + j]] over
   a weak [j < 256], then counts [F[l]] down, repeated while it is above 0. *)
let repeated_row ?opts () =
  let x = int_param ~name:"X" 0 (64 * 256) and f = int_param ~name:"F" 1 64 in
  let l = Ops.range ~axis_type:Weak (Int 64) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 256) [ 1 ]
  and t = Ops.loop 2 in
  let at = Ops.O.((l * int 256) + j) and xt = Ops.after x [ t ] in
  let row =
    Ops.end_ (Ops.store (element xt at) Ops.O.(element xt at + i32 1)) [ j ]
  in
  let fr = Ops.after f [ row ] in
  let left = Ops.O.(element fr l - i32 1) in
  let step =
    Ops.backedge
      (Ops.store (element fr l) left)
      ~loop:t
      ~cond:Ops.O.(i32 0 < left)
  in
  weak_kernel ?opts [ Ops.end_ step [ l ] ]

(* Over weak [i < 32] and [j < 32], a loop whose trip adds [Σ_r A[i, r] B[r, j]]
   over [r < 128] of float16 operands, summed in float32, to [C[i, j]], then
   counts [F[i, j]] down, repeated while it is above 0: the sum over [r] reads
   [A] as each trip leaves it, so it runs inside the back edge, and [i] and [j]
   around it. A tensor core's first choice of axes takes [j], [i] and [r]. *)
let repeated_product () =
  let m = 32 and k = 128 and n = 32 in
  let c = Shape.param ~shape:[ Ops.Int (m * n) ] 0 Float32
  and a = Shape.param ~shape:[ Ops.Int (m * k) ] 1 Float16
  and b = Shape.param ~shape:[ Ops.Int (k * n) ] 2 Float16
  and f = int_param ~name:"F" 3 (m * n) in
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and r = Ops.range ~axis_type:Weak (Int k) [ 2 ]
  and t = Ops.loop 3 in
  let at x idx = Ops.cast (Ops.index x [ idx ]) Float32 in
  let sum =
    Ops.reduce
      (at (Ops.after a [ t ]) ((i * int k) + r) * at b ((r * int n) + j))
      Add [ r ]
  in
  let cell = Ops.index (Ops.after c [ t ]) [ (i * int n) + j ] in
  let fr = Ops.after f [ Ops.store cell (cell + sum) ] in
  let left = element fr ((i * int n) + j) - i32 1 in
  let step =
    Ops.backedge
      (Ops.store (element fr ((i * int n) + j)) left)
      ~loop:t
      ~cond:(i32 0 < left)
  in
  weak_kernel [ Ops.end_ step [ i; j ] ]

(* Over a weak [l < 64], a loop whose trip adds 1 to the row [X[w l + j]] over a
   weak [j < w], [w] of 16384, repeated while [X[w l]] is below [T[l]]: every
   store depends on [j], the larger range. *)
let repeated_wide_row () =
  let w = 16384 in
  let x = int_param ~name:"X" 0 (64 * w) and bound = int_param ~name:"T" 1 64 in
  let l = Ops.range ~axis_type:Weak (Int 64) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int w) [ 1 ]
  and t = Ops.loop 2 in
  let open Ops.O in
  let at = (l * int w) + j and xt = Ops.after x [ t ] in
  let row =
    Ops.end_ (Ops.store (element xt at) (element xt at + i32 1)) [ j ]
  in
  let first = element (Ops.after x [ row ]) (l * int w) in
  let step = Ops.backedge row ~loop:t ~cond:(first < element bound l) in
  weak_kernel [ Ops.end_ step [ l ] ]

(* Parameters [0] and [1] of a call's body. *)
let p0 = int_param ~name:"p" 0 1
let p1 = int_param ~name:"q" 1 1

(* The workgroup and thread indices of [k ()] lowered for CUDA, its calls'
   bodies lowered first, as a program's are. *)
let threads_on_cuda k =
  let name u = match Ops.arg u with String s -> s | _ -> "" in
  List.filter_map
    (fun u -> if Ops.op u = Op.Special then Some (name u) else None)
    (Ops.toposort ~calls:Skip (Codegen.full_rewrite_to_sink (k ()) sm_89))

(* The contents of slot 0 after one run of [k ()] on CUDA with [inputs], by
   [on]'s renderer. *)
let on_cuda_out ?(on = on_cuda) k inputs =
  let d, r = on () in
  List.assoc 0 (Run.on d (compiled_for r (k ())) inputs)

(* [T[t] = t] over local threads [t < 8], ended, then [C[t] = T[7 - t]] from the
   threads' stores: the second end reads what the first stored. With [split],
   [t] is [2 t0 + t1] over [t0 < 4] and [t1 < 2], and [C[t] = T[2 t0 + 1 -
   t1]]. *)
let dependent_local_ends ~split () =
  let c = int_param ~name:"C" 0 8 in
  let tmp = Shape.placeholder ~slot:10 ~addrspace:Local [ 8 ] Int32 in
  let ranges, t, back =
    if not split then
      let t = Ops.range ~axis_type:Local (Int 8) [ 0 ] in
      ([ t ], t, Ops.O.(Ops.int 7 - t))
    else
      let t0 = Ops.range ~axis_type:Local (Int 4) [ 0 ]
      and t1 = Ops.range ~axis_type:Local (Int 2) [ 1 ] in
      ( [ t0; t1 ],
        Ops.O.((t0 * Ops.int 2) + t1),
        Ops.O.((t0 * Ops.int 2) + Ops.int 1 - t1) )
  in
  let st = Ops.end_ (Ops.store (element tmp t) (Ops.cast t Int32)) ranges in
  let read = element (Ops.after tmp [ st ]) back in
  effect_kernel [ Ops.end_ (Ops.store (element c t) read) ranges ]

let lanes_and_threads =
  let name (n, _, _, _) = n in
  group "lanes and threads"
    [
      cases
        "an end reading the stores of an end of its threads runs after it on \
         CUDA"
        ~id:fst
        [
          ("8 threads", (false, List.init 8 (fun i -> 7 - i)));
          ("4 by 2 threads", (true, List.init 8 (fun i -> i lxor 1)));
        ]
        (fun (_, (split, expected)) ->
          equal (array Dtypes.value) (int_values expected)
            (on_cuda_out (dependent_local_ends ~split) []));
      cases
        "a register store or a loop's condition along a range keeps it from \
         lanes"
        ~id:name
        [
          ("R[0] scratch", scratch_zero, iota 8, upcast 0 4);
          ("R[r // 4] scratch", scratch_quarter, iota 8, upcast 0 4);
          ("R[2x + y] scratch", scratch_two, iota 8, upcast 1 4);
          ("R[r]; R[r + 1]", scratch_next, iota 8, upcast 0 4);
          ("S[0] = T[r]", register_table, [], upcast 0 4);
          ("S[0] = T[1] valid where r < 4", valid_where_low_load, [], upcast 0 8);
          ("a count to r + 1", to_step, iota 4, upcast 0 2);
          ("a count to T[r]", to_table, iota 4, upcast 0 2);
          ("R[0] = A[8i] then a sum, i upcast", then_reduce, iota 32, upcast 0 2);
        ]
        (fun (_, k, inputs, opt) ->
          no_lanes (fun () -> ignore (effects_of (k [ opt ]) inputs [ 0 ])));
      cases "the axes a register store depends on are not upcastable" ~id:fst
        [
          ("R[0] scratch", (scratch_zero, []));
          ("R[0] = S[0] + 1", (through_other, [ 0 ]));
        ]
        (fun (_, (k, expected)) ->
          let s = Postrange.Scheduler.v (k [] ()) (Lazy.force host) in
          equal (list int) expected (Postrange.Scheduler.upcastable_dims s));
      test "R[0] scratch over a range made global takes no lanes" (fun () ->
          no_lanes (fun () ->
              Codegen.to_program (scratch_zero [ upcast 0 4 ] ()) sm_89));
      cases
        "a register kernel whose stores hold one value at every step takes \
         lanes"
        ~id:(fun (n, _, _, _, _) -> n)
        [
          ("a count to 3", to_three, iota 4, upcast 0 2, [ 3; 4; 5; 6 ]);
          ( "R[0] = S[0] + 1",
            through_other,
            iota 8,
            upcast 0 4,
            List.init 8 (fun x -> x + 6) );
          ( "R[0] = 5 after G[r] = r",
            ordered_after,
            iota 8,
            upcast 0 4,
            List.init 8 (fun x -> x + 5) );
          ( "R[0] = A[8i] then a sum, j unrolled",
            then_reduce,
            iota 32,
            upcast 1 4,
            List.init 4 (fun i -> (72 * i) + 28) );
          ( "R[0] = a sum, j unrolled",
            reduced_into,
            iota 32,
            upcast 1 4,
            List.init 4 (fun i -> (64 * i) + 28) );
          (* every store is gated by [r < 4], so the loop runs 4 trips *)
          ( "R[0] = 5 valid where r < 4",
            valid_where_low,
            [],
            upcast 0 4,
            [ 5; 5; 5; 5; 0; 0; 0; 0 ] );
        ]
        (fun (_, k, inputs, opt, expected) ->
          writes (k [ opt ]) inputs [ expected ] ());
      test "R[0] scratch on CUDA threads computes each step" (fun () ->
          equal (array Dtypes.value)
            (int_values (List.init 8 succ))
            (on_cuda_out (scratch_zero []) (iota 8)));
      cases
        "a range whose steps share storage with the code around it takes no \
         threads on CUDA"
        ~id:fst
        [
          ("G[n - 1] read after", read_after 64);
          ("R[0] read after", fun () -> live_out ());
          ("G[0] written before", written_before 64);
          ("G[r] written by a call", by_call 64);
          ("G[r] written by code", by_code 64);
        ]
        (fun (_, k) -> equal (list string) [] (threads_on_cuda k));
      test
        "a range whose steps share only what no code writes takes threads on \
         CUDA" (fun () ->
          equal (list string) [ "gidx0" ]
            (threads_on_cuda (call_beside_read ~opts:[])));
      cases
        "a range whose steps share storage with the code around it takes no \
         local split"
        ~id:fst
        [
          ("G[n - 1] read after", read_after ~opts:[ local 0 4 ] 64);
          ("G[0] written before", written_before ~opts:[ local 0 4 ] 64);
        ]
        (fun (_, k) ->
          raises_match (Exn.invalid_arg ~sub:"shares storage with its steps")
            (fun () -> Codegen.to_program (k ()) sm_89));
      cases "a body lowered to its lines writes what its stores and calls write"
        ~id:fst
        [
          ("a store", (Ops.store (first_cell p0) (first_cell p1), Some [ 0 ]));
          ("code", (custom_code "{0}[0] = 1;" [ first_cell p1 ], Some [ 1 ]));
        ]
        (fun (_, (line, expected)) ->
          let body = Ops.sink [ line ] in
          let lines =
            Ops.v Op.Linear
              ~src:(Ops.toposort ~calls:Skip body)
              ~arg:(String "f")
          in
          equal (option (list int)) expected (Shape.written_params lines));
      cases
        "a range whose steps share storage with the code around it computes \
         its serial values on CUDA"
        ~id:(fun (n, _, _, _, _) -> n)
        [
          ( "G[65535] read after",
            on_cuda,
            read_after 65536,
            iota 65536,
            [ 65535 ] );
          ("R[0] read after", on_cuda, (fun () -> live_out ()), iota 8, [ 7 ]);
          ( "G[0] written before",
            on_cuda,
            written_before 65536,
            iota 65536,
            List.init 65536 (fun x -> x + 5) );
          (* only C calls a kernel or code *)
          ( "G[65535] written by a call",
            cuda_in_c,
            by_call 65536,
            iota 65536,
            [ 65535 ] );
          ( "G[65535] written by code",
            cuda_in_c,
            by_code 65536,
            iota 65536,
            [ 65535 ] );
        ]
        (fun (_, on, k, inputs, expected) ->
          equal (array Dtypes.value) (int_values expected)
            (on_cuda_out ~on k inputs));
      test "a range inside a back edge takes no threads" (fun () ->
          equal (list string) [ "gidx0"; "lidx0" ]
            (threads_on_cuda (fun () -> repeated_row ())));
      test "a range inside a back edge takes no local split" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"takes no threads") (fun () ->
              Codegen.to_program (repeated_row ~opts:[ local 1 16 ] ()) sm_89));
      test "a range inside a back edge computes its serial values on CUDA"
        (fun () ->
          let trips = List.init 64 (fun l -> (l mod 3) + 1) in
          let x = List.init (64 * 256) Fun.id in
          let expected = List.map (fun e -> e + List.nth trips (e / 256)) x in
          equal (array Dtypes.value) (int_values expected)
            (on_cuda_out
               (fun () -> repeated_row ())
               [ (0, int_values x); (1, int_values trips) ]));
      test "a reduction inside a back edge takes no tensor core" (fun () ->
          let r =
            Renderer.v ~tensor_cores:Tc.cuda_sm80 (target "CUDA" "CUDA" "sm_89")
          in
          let s = Postrange.Scheduler.v (repeated_product ()) r in
          let first =
            Opt.Tc { axis = 0; tc_select = -1; tc_opt = 0; use_tc = 1 }
          in
          match Postrange.Scheduler.apply_opt s first with
          | Ok _ -> fail "a tensor core took a reduction inside a back edge"
          | Error (lazy why) -> contains ~sub:"so no tensor core" why);
      (* Each block would repeat the row apart, reading [X[w l]] that another
         block writes: [l] splits. *)
      test "a range inside a back edge runs in no host block" (fun () ->
          equal (option sint) (Some (Int 64)) (host_split repeated_wide_row);
          let bound = List.init 64 (fun l -> (l mod 5) + 1) in
          let inputs = [ (1, int_values bound) ] in
          match effects_of repeated_wide_row inputs [ 0 ] with
          | [ x ] ->
              equal no_cells []
                (cells_unlike (fun e -> List.nth bound (e / 16384)) x)
          | _ -> assert false);
    ]

(* Threads of a workgroup

   Consecutive threads of a SIMD group read one address or consecutive ones
   where a load allows it, so that the group's load coalesces. The readout sums
   over a batch and a horizon, which no load reads at unit stride, a value whose
   second operand it reads along an output axis: its fastest threads, [lidx0]
   ([lid.x] on Metal), take consecutive outputs, and the first operand, which no
   output of that axis reads apart, is one address for them. Grouping the batch
   from the top, as tinygrad names [r_3_256_16_64_64], read the second operand
   1048576 floats apart from one [lid.x] to the next.

   A map whose workgroup spans two output axes stores along the inner one, the
   output's unit stride, from consecutive [lidx0]: each thread's elements follow
   the previous thread's. Taking the outer axis first, as tinygrad orders the
   splits, put [lidx0] on the rows: the threads of [rmsnorm]'s scaled map stored
   4 floats a thread, 64 floats apart. *)

(* The value of the index [i] with [lidx0] at [t] and every other index, of a
   workgroup, a thread or a loop, at 0. *)
let index_at i t =
  let element u =
    let value v =
      Some (u, Ops.const ~dtype:(Ops.dtype u) (`Int (Bigint.of_int v)))
    in
    match (Ops.op u, Ops.arg u) with
    | Special, String "lidx0" -> value t
    | (Special | Range), _ -> value 0
    | _ -> None
  in
  let subs = List.filter_map element (Ops.toposort ~calls:Skip i) in
  Shape.sym_infer (Sym (Ops.substitute ~calls:Skip ~pass:Fixed_point i subs)) []

(* The address, in elements, that the load [l] reads with [lidx0] at [t] and
   every other index at 0. *)
let address_at l t = index_at (Ops.get_idx (Ops.nth (Ops.nth l 0) 1)) t

(* The loads of global memory among a program's instructions. *)
let global_loads prg =
  List.filter
    (fun u ->
      Ops.op u = Op.Load
      && Ops.op (Ops.nth u 0) = Op.Index
      && Ops.addrspace (Ops.nth (Ops.nth u 0) 0) = Some Dtype.Global)
    (Ops.src (Ops.nth prg 1))

let threads_of_workgroups =
  let on_gpu row = row "case" = "readout" && row "target" <> "clang" in
  cases
    "consecutive lid.x threads of the readout read one address or consecutive \
     ones"
    ~id:(fun row -> row "name")
    (List.filter on_gpu (Golden.rows "cases.golden"))
    (fun row ->
      let steps =
        List.map
          (fun l -> address_at l 1 - address_at l 0)
          (global_loads (program row))
      in
      equal (list int) [ 0; 1 ] (List.sort_uniq Int.compare steps))

(* The first address, in elements, that the store [s] writes with [lidx0] at [t]
   and every other index at 0, and how many elements it writes: one through an
   index, a run through a shrink of its buffer. *)
let stored_at s t =
  let target = Ops.nth s 0 in
  match Ops.op target with
  | Op.Shrink ->
      let n = Shape.sym_infer (Sym (Ops.nth target 2)) [] in
      (index_at (Ops.nth target 1) t, n)
  | _ -> (index_at (Ops.get_idx (Ops.nth target 1)) t, 1)

(* The stores of global memory among a program's instructions. *)
let global_stores prg =
  List.filter
    (fun u ->
      Ops.op u = Op.Store
      && Ops.addrspace (Ops.buf_uop (Ops.nth u 0)) = Some Dtype.Global)
    (Ops.src (Ops.nth prg 1))

(* The addresses, in order, that a thread with [lidx0] at [t] and every other
   index at 0 stores to among [stores]. *)
let stored_by stores t =
  List.sort Int.compare
    (List.concat_map
       (fun s ->
         let a, n = stored_at s t in
         List.init n (( + ) a))
       stores)

(* The programs of the recorded GPU maps whose workgroups span two local axes,
   each with its case's name. *)
let two_axis_maps () =
  let is_map row =
    not
      (List.exists
         (fun u -> Ops.op u = Op.Reduce)
         (Ops.toposort ~calls:Skip (kernel_of (row "name"))))
  in
  let two_locals prg =
    match Ops.arg prg with
    | Program p ->
        let spans = function Ops.Int n -> n > 1 | Sym _ -> true in
        List.length (List.filter spans p.local_size) >= 2
    | _ -> false
  in
  rows
  |> List.filter (fun row ->
      compiles row && row "target" <> "clang" && is_map row)
  |> List.map (fun row -> (row "name", program row))
  |> List.filter (fun (_, prg) -> two_locals prg)

(* The addresses each such map stores to with [lidx0] at 0 and at 1, which are
   two runs, one after the other. *)
let map_threads =
  test
    "consecutive lid.x threads of a map over two local axes store one run \
     after another" (fun () ->
      let maps = two_axis_maps () in
      at_least int ~msg:"maps over two local axes" ~than:1 (List.length maps);
      let apart (name, prg) =
        let stores = global_stores prg in
        let first = stored_by stores 0 and second = stored_by stores 1 in
        let n = List.length first and a = List.hd first in
        let run a = List.init n (( + ) a) in
        if first = run a && second = run (a + n) then None
        else Some (name, first, second)
      in
      equal
        (list (triple string (list int) (list int)))
        []
        (List.filter_map apart maps))

(* [o] [[r; t; h; d]] of [x] [[r; h; t; d]], bfloat16: heads of [d] channels
   merged back into their tokens, as a transformer does after attention. *)
let head_transpose ~r ~h ~t ~d =
  let o = Shape.param ~shape:[ Ops.Int (r * t * h * d) ] 0 Bfloat16
  and x = Shape.param ~shape:[ Ops.Int (r * h * t * d) ] 1 Bfloat16 in
  let open Ops.O in
  let rr = Ops.range ~axis_type:Weak (Int r) [ 0 ]
  and tt = Ops.range ~axis_type:Weak (Int t) [ 1 ]
  and hh = Ops.range ~axis_type:Weak (Int h) [ 2 ]
  and dd = Ops.range ~axis_type:Weak (Int d) [ 3 ] in
  let src = (((((rr * int h) + hh) * int t) + tt) * int d) + dd
  and dst = (((((rr * int t) + tt) * int h) + hh) * int d) + dd in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store (Ops.index o [ dst ]) (Ops.index x [ src ]))
        [ rr; tt; hh; dd ];
    ]

(* A head of 110 channels, which no power of two past 2 divides: its lid.x
   threads, consecutive in a SIMD group, store at least 16 bytes of bfloat16
   together (D501), where tinygrad's 2 store 4. *)
let transpose_lanes () =
  let prg = Codegen.linearize (head_transpose ~r:2 ~h:4 ~t:256 ~d:110) sm_89 in
  match Ops.arg prg with
  | Program { local_size = Ops.Int n :: _; _ } ->
      at_least int ~msg:"bytes a SIMD group's lid.x threads store together"
        ~than:16 (n * 2)
  | _ -> fail "a program of no known lid.x threads"

(* Hand-written kernels on the host

   Kernels a builder writes whole, run on the host, each reading back what it
   stores. *)

(* Three steps of [r] padded to four, each padded step a no-op: [C[0] = C[0] + r
   + 1], read before any store, stores 3 at the last step; and a loop counting a
   register from 0 to 3 stores 3, its padded step leaving the register as it was
   and leaving the loop. *)
let padded_steps store () =
  let r = effect_loop 3 0 in
  let c = int_param ~name:"C" 0 1 in
  let opts = [ Opt.Padto { axis = 0; amount = 4 } ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ (store r c) [ r ] ]

let padded_stores =
  [
    ( "read before it is stored",
      fun r c ->
        let cell = first_cell c in
        Ops.store cell Ops.O.(Ops.load cell [] + Ops.cast r Int32 + i32 1) );
    ( "counted by a loop",
      fun r c ->
        let cnt = Shape.placeholder ~slot:1 ~addrspace:Reg [ 1 ] Int32 in
        let l = Ops.loop 1 in
        let cnt_r = Ops.after cnt [ r ] in
        let cnt0 = Ops.after cnt_r [ Ops.store (first_cell cnt_r) (i32 0) ] in
        let next =
          Ops.O.(Ops.load (first_cell (Ops.after cnt0 [ l ])) [] + i32 1)
        in
        let step =
          Ops.backedge
            (Ops.store (first_cell cnt0) next)
            ~loop:l
            ~cond:Ops.O.(next <> i32 3)
        in
        Ops.store (first_cell c)
          (Ops.load (first_cell (Ops.after cnt0 [ step ])) []) );
  ]

(* [C[0] = B[A[0] + A[1]]]: the sum over [k] is the index of a load. *)
let sum_as_index () =
  let k = effect_loop 2 0 in
  let c = int_param ~name:"C" 0 1
  and a = int_param ~name:"A" 1 2
  and b = int_param ~name:"B" 2 4 in
  let i = Ops.reduce (Ops.load (element a k) []) Op.Add [ k ] in
  effect_kernel [ Ops.store (first_cell c) (Ops.load (element b i) []) ]

(* [C[0]] is the sum of [A[1]] over a range of one trip. *)
let one_trip_sum () =
  let c = int_param ~name:"C" 0 1 and a = int_param ~name:"A" 1 2 in
  let sum = Ops.reduce (element a (Ops.int 1)) Op.Add [ effect_loop 1 0 ] in
  effect_kernel [ Ops.store (first_cell c) sum ]

(* [old = A[0]], then a loop storing [A[0] = 9], then [A[1] = old]: the loop
   waits on [old], so [A[1]] holds what [A[0]] held. The loop runs twice, or,
   bounded by nothing but its wait on [old], until [A[0]] is 9. *)
let snapshot ~counted () =
  let a = int_param ~name:"A" 0 2 in
  let old = Ops.load (first_cell a) [] in
  let stored =
    if counted then
      let r = effect_loop 2 0 in
      Ops.end_ (Ops.store (first_cell (Ops.after a [ old; r ])) (i32 9)) [ r ]
    else
      let l =
        Ops.v Range
          ~src:[ Ops.after (Ops.v Noop) [ old ] ]
          ~arg:(Range { axis_type = Weak; axis_id = [ 0 ] })
      in
      let w = Ops.store (first_cell (Ops.after a [ l ])) (i32 9) in
      Ops.backedge w ~loop:l
        ~cond:Ops.O.(Ops.load (first_cell (Ops.after a [ w ])) [] <> i32 9)
  in
  effect_kernel [ Ops.store (element (Ops.after a [ stored ]) (Ops.int 1)) old ]

(* [P[0] = 8], then [Q[0] = 64] in a loop of no trip ordered after it: the loop
   runs no time, and the store before it runs. *)
let before_empty_loop () =
  let r = effect_loop 0 0 in
  let p = int_param ~name:"P" 0 1 and q = int_param ~name:"Q" 1 1 in
  let q_at = first_cell (Ops.after q [ Ops.store (first_cell p) (i32 8); r ]) in
  effect_kernel [ Ops.end_ (Ops.store q_at (i32 64)) [ r ] ]

(* [A[0] = 7], then [B[0] = A[s]] through the shrink of [A] from [s] to [s + 1],
   [s] a 0 ordered after the store: the shrink keeps every element, but its
   start keeps the store before the read. *)
let shrink_after_store () =
  let a = int_param ~name:"A" 0 1 and b = int_param ~name:"B" 1 1 in
  let s = Ops.after (Ops.int 0) [ Ops.store (first_cell a) (i32 7) ] in
  let view = Shape.shrink a [ Some (Sym s, Sym Ops.O.(s + int 1)) ] in
  effect_kernel [ Ops.store (first_cell b) (Ops.load (first_cell view) []) ]

(* [X = shuffle X], the four elements of [X] reversed by code in the target's
   language whose value states its shape, a vector of four. *)
let reversed_by_code () =
  let x = int_param ~name:"X" 0 4 in
  let shuffle =
    Ops.native
      ~returns:(Ops.Like (Shape.param ~shape:[ Int 4 ] (-1) Int32))
      (Ops.Format "__builtin_shufflevector({0}, {0}, 3, 2, 1, 0)")
  in
  let lanes =
    Shape.stack (List.init 4 (fun i -> Ops.load (element x (Ops.int i)) []))
  in
  effect_kernel [ Ops.store x (Ops.call shuffle [ lanes ]) ]

(* [x = 1] after [A[0] += 1] and [y = 2] after [A[1] = 8], then [B[0] = (x * x *
   y as a bool ? x : y) % 1]: the value folds to 0, and each store runs once. *)
let fold_of_ordered () =
  let a = int_param ~name:"A" 0 2 and b = int_param ~name:"B" 1 1 in
  let incr =
    Ops.store (first_cell a) Ops.O.(Ops.load (first_cell a) [] + Ops.int 1)
  in
  let x = Ops.after (i32 1) [ incr ]
  and y = Ops.after (i32 2) [ Ops.store (element a (Ops.int 1)) (i32 8) ] in
  let v = Ops.where (Ops.cast Ops.O.(x * x * y) Bool) x y in
  effect_kernel [ Ops.store (first_cell b) Ops.O.(v % Ops.int 1) ]

(* [B[0] = (A[0] + 1 after A[1] = 7) * 0]: the product folds to 0, and the store
   runs. *)
let fold_of_unloaded () =
  let a = int_param ~name:"A" 0 2 and b = int_param ~name:"B" 1 1 in
  let st = Ops.store (element a (Ops.int 1)) (i32 7) in
  let v = Ops.after Ops.O.(first_cell a + Ops.int 1) [ st ] in
  effect_kernel [ Ops.store (first_cell b) Ops.O.(v * Ops.int 0) ]

(* [B[0] = A[0] * 2], [A[0]] read after [A[0] = 7], simplified as it is
   built. *)
let simplified_read () =
  let a = int_param ~name:"A" 0 1 and b = int_param ~name:"B" 1 1 in
  let read = Ops.after (first_cell a) [ Ops.store (first_cell a) (i32 7) ] in
  effect_kernel
    [ Ops.store (first_cell b) (Shape.simplify Ops.O.(read * Ops.int 2)) ]

(* [B[i] = A[0 valid where g] + 1] over [i < 2], [g] a false after [A[0] = 7]:
   the load reads 0 where the gate fails, and the store runs. *)
let gate_after_store () =
  let a = int_param ~name:"A" 0 1 and b = int_param ~name:"B" 1 2 in
  let i = effect_loop 2 0 in
  let g = Ops.after (Ops.bool false) [ Ops.store (first_cell a) (i32 7) ] in
  let v = Ops.O.(element a (Shape.valid (Ops.int 0) g) + Ops.int 1) in
  effect_kernel [ Ops.end_ (Ops.store (element b i) v) [ i ] ]

(* [A[r] = [7][0 if r < 2]] over [r < 4]. *)
let stack_at_masked () =
  let a = int_param ~name:"A" 0 4 and r = effect_loop 4 0 in
  let i = Shape.valid (i32 0) Ops.O.(r < Ops.int 2) in
  let lanes = Ops.v Op.Stack ~src:[ i32 7 ] in
  effect_kernel
    [ Ops.end_ (Ops.store (element a r) (Ops.index lanes [ i ])) [ r ] ]

(* The table [[1; 2]; [3; 4]]. *)
let table22 () =
  let row l = Shape.stack (List.map i32 l) in
  Shape.stack [ row [ 1; 2 ]; row [ 3; 4 ] ]

(* [A[2i + j] = T[i][j]] over [i, j < 2]. *)
let table_two_axes () =
  let a = int_param ~name:"A" 0 4 in
  let i = effect_loop 2 0 and j = effect_loop 2 1 in
  let st =
    Ops.store
      (element a Ops.O.((i * Ops.int 2) + j))
      (Ops.index (table22 ()) [ i; j ])
  in
  effect_kernel [ Ops.end_ st [ j; i ] ]

(* [B[0] = T[A[1]][1]] and [A[0] += 1]. *)
let table_ordered_axis () =
  let a = int_param ~name:"A" 0 2 and b = int_param ~name:"B" 1 1 in
  let incr =
    Ops.store (first_cell a) Ops.O.(Ops.load (first_cell a) [] + Ops.int 1)
  in
  let row = Ops.load (element a (Ops.int 1)) [] in
  effect_kernel
    [ Ops.store (first_cell b) (Ops.index (table22 ()) [ row; i32 1 ]); incr ]

(* [B[0] = T[A[0]][A[1]]], one index after the other. *)
let table_row_then_lane () =
  let a = int_param ~name:"A" 0 2 and b = int_param ~name:"B" 1 1 in
  let load k = Ops.load (element a (Ops.int k)) [] in
  let row = Ops.index (table22 ()) [ load 0 ] in
  effect_kernel [ Ops.store (first_cell b) (Ops.index row [ load 1 ]) ]

(* The stores [A[j] = 7 + 2j] for [j < n], and the [n] lanes [A[j]] each read
   after its own. *)
let stored_lanes a n =
  let stores =
    List.init n (fun j ->
        Ops.store (element a (Ops.int j)) (Ops.int (7 + (2 * j))))
  in
  let read j st = Ops.load (element (Ops.after a [ st ]) (Ops.int j)) [] in
  (stores, Shape.stack (List.mapi read stores))

(* [A[2] = L[0]], [L] two stored lanes. *)
let lane_of_stored () =
  let a = int_param ~name:"A" 0 3 in
  let stores, l = stored_lanes a 2 in
  let st = Ops.store (element a (Ops.int 2)) (Ops.index l [ i32 0 ]) in
  effect_kernel (st :: stores)

(* [A[4 + i] = L[i]] over [i < 2], [L] four stored lanes. *)
let lanes_of_stored () =
  let a = int_param ~name:"A" 0 6 in
  let i = effect_loop 2 0 in
  let stores, l = stored_lanes a 4 in
  let st = Ops.store (element a Ops.O.(Ops.int 4 + i)) (Ops.index l [ i ]) in
  effect_kernel (Ops.end_ st [ i ] :: stores)

(* [A[r] = B[r + o] + 1] over an upcast [r < 4], [o] a 0 after [C[0] = 5]: each
   lane reads at its own address, after the store. *)
let upcast_offset_after_store () =
  let a = int_param ~name:"A" 0 4
  and b = int_param ~name:"B" 1 4
  and c = int_param ~name:"C" 2 1 in
  let r = Ops.range ~axis_type:Upcast (Int 4) [ 0 ] in
  let o = Ops.after (Ops.int 0) [ Ops.store (first_cell c) (i32 5) ] in
  let v = Ops.O.(element b (r + o) + Ops.int 1) in
  effect_kernel [ Ops.end_ (Ops.store (element a r) v) [ r ] ]

(* [B[0] = (int32 bits of A)[1]], [A] four int16 loaded whole: lane 1 holds
   [A[2]] in its low half and [A[3]] in its high half. *)
let bitcast_widened () =
  let a = Shape.param ~shape:[ Int 4 ] ~name:"A" 0 Int16
  and b = int_param ~name:"B" 1 1 in
  let v = Ops.bitcast (Ops.load (Ops.index a []) []) Int32 in
  effect_kernel [ Ops.store (first_cell b) (Ops.index v [ Ops.int 1 ]) ]

(* [B[0] = (uint16 bits of A + 1)[3]], [A] two uint32: lane 3 is the high half
   of [A[1] + 1]. *)
let bitcast_narrowed () =
  let a = Shape.param ~shape:[ Int 2 ] ~name:"A" 0 Uint32
  and b = Shape.param ~shape:[ Int 1 ] ~name:"B" 1 Uint16 in
  let v = Ops.bitcast Ops.O.(Ops.index a [] + Ops.int 1) Uint16 in
  effect_kernel [ Ops.store (first_cell b) (Ops.index v [ Ops.int 3 ]) ]

(* [B[0] = max over r < 3 of ([2.0] reciprocal after r)[0 after r]]. *)
let shaped_after_range () =
  let b = Shape.param ~shape:[ Int 1 ] ~name:"B" 0 Float32 in
  let r = effect_loop 3 0 in
  let lanes = Ops.v Op.Stack ~src:[ Ops.float ~dtype:Float32 2. ] in
  let value = Ops.after (Ops.alu lanes Op.Recip []) [ r ] in
  let read = Ops.index value [ Ops.after (i32 0) [ r ] ] in
  effect_kernel [ Ops.store (first_cell b) (Ops.reduce read Op.Max [ r ]) ]

(* [s = sum over i < 3 of A * (i + 1)], each term after [C[0] += 1], and [B[0] =
   s[0] + s[1]]: the store runs once a trip. *)
let shaped_after_counted () =
  let a = int_param ~name:"A" 0 2
  and b = int_param ~name:"B" 1 1
  and c = int_param ~name:"C" 2 1 in
  let i = effect_loop 3 0 in
  let incr =
    Ops.store (first_cell c)
      Ops.O.(Ops.load (first_cell (Ops.after c [ i ])) [] + Ops.int 1)
  in
  let term = Ops.O.(Ops.load (Ops.index a []) [] * (i + Ops.int 1)) in
  let s = Ops.reduce (Ops.after term [ incr ]) Op.Add [ i ] in
  let lane k = Ops.index s [ Ops.int k ] in
  effect_kernel [ Ops.store (first_cell b) Ops.O.(lane 0 + lane 1) ]

(* [A[i + 1] = A[i]] over [i < 4]. *)
let copies_forward () =
  let a = int_param ~name:"A" 0 5 in
  let i = effect_loop 4 0 in
  let st = Ops.store (element a Ops.O.(i + Ops.int 1)) (element a i) in
  effect_kernel [ Ops.end_ st [ i ] ]

(* [A[1] = [7; 7; 7][A[0] % 3]] after [A[0] = 1]: the index of an expansion
   waits on the store. *)
let expansion_after_store () =
  let a = int_param ~name:"A" 0 2 in
  let a = Ops.after a [ Ops.store (first_cell a) (i32 1) ] in
  let i = Ops.O.(Ops.load (first_cell a) [] % Ops.int 3) in
  let sevens = Shape.expand (Ops.v Op.Stack ~src:[ i32 7 ]) [ Ops.Int 3 ] in
  effect_kernel [ Ops.store (element a (Ops.int 1)) (Ops.index sevens [ i ]) ]

(* [O[0] = C[1]], read where [F[0]] holds, after [S[0] = 77], where [F[1]]
   holds. *)
let gated_before_and_after () =
  let o = int_param ~name:"O" 0 1
  and f = Shape.param ~shape:[ Int 2 ] ~name:"F" 1 Bool
  and s = int_param ~name:"S" 2 1
  and c = int_param ~name:"C" 3 2 in
  let flag k = element f (Ops.int k) in
  let before = Shape.valid (Ops.int 1) (flag 0) in
  let st = Ops.store (first_cell s) (i32 77) in
  let at = Shape.valid (Ops.after before [ st ]) (flag 1) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.store (first_cell o) (element c at) ]

(* [C[i] = S[i] + S[i + n / 2]] over [i < n / 2], [S] a register stage over [r <
   n] of [A + 1], four elements padded to [n], plus [r % 2] where [split]. *)
let padded_stage (n, (before, after), split) () =
  let c = int_param ~name:"C" 0 (n / 2) and a = int_param ~name:"A" 1 4 in
  let r = effect_loop n 1 and i = effect_loop (n / 2) 0 in
  let one_more = Ops.add (Ops.index a []) (Ops.int 1) in
  let padded = Shape.pad one_more [ Some (Ops.Int before, Ops.Int after) ] in
  let v = Ops.index padded [ r ] in
  let v =
    if split then Ops.add v (Ops.cast Ops.O.(r % Ops.int 2) Int32) else v
  in
  let stage =
    Ops.v ~src:[ v; r ]
      ~arg:(Stage { device = None; addrspace = Reg; keep = Whole })
      Op.Stage
  in
  let at k = Ops.index stage [ Ops.add i (Ops.int k) ] in
  effect_kernel
    [ Ops.end_ (Ops.store (element c i) (Ops.add (at 0) (at (n / 2)))) [ i ] ]

(* [B[i] = (A + A)[i - 1]], 0 where [i - 1] is past [A]'s 4 elements, over [i <
   6]: the sum is one vector on a host. *)
let vector_at_masked () =
  let b = int_param ~name:"B" 0 6 and a = int_param ~name:"A" 1 4 in
  let i = effect_loop 6 0 in
  let inside = Ops.O.((i >= Ops.int 1) land (i < Ops.int 5)) in
  let at = Shape.valid Ops.O.(i - Ops.int 1) inside in
  let whole = Ops.index a [] in
  let v = Ops.index (Ops.add whole whole) [ at ] in
  effect_kernel [ Ops.end_ (Ops.store (element b i) v) [ i ] ]

(* [B[0] = C[A[0]]], [A[0]] an index no load reads. *)
let read_coordinate () =
  let a = int_param ~name:"A" 0 1
  and b = int_param ~name:"B" 1 1
  and c = int_param ~name:"C" 2 3 in
  effect_kernel [ Ops.store (first_cell b) (element c (first_cell a)) ]

(* [R[i] = A[i]], then [S[i] = A[i + n]], then [B[i] = R[i] + S[i]], over [i <
   n]: [R] is allocated and [S] a buffer, registers of one slot. *)
let allocation_beside_buffer n () =
  let b = int_param ~name:"B" 0 n and a = int_param ~name:"A" 1 (2 * n) in
  let i = effect_loop n 0 in
  let r = Shape.alloc ~slot:(-1) ~addrspace:Reg [ Int n ] Int32
  and s = Shape.placeholder ~slot:(-1) ~addrspace:Reg [ n ] Int32 in
  let r = Ops.after r [ Ops.store (element r i) (element a i) ] in
  let set =
    Ops.store (element (Ops.after s [ r ]) i) (element a Ops.O.(i + Ops.int n))
  in
  let sum =
    Ops.O.(element (Ops.after r [ set ]) i + element (Ops.after s [ set ]) i)
  in
  effect_kernel [ Ops.end_ (Ops.store (element b i) sum) [ i ] ]

(* [x = A[0]] and [y = F[0]], a call that reads [x] and writes [A[0]] and [O],
   then [A[1] = x + A[0]] and [F[1] = y]: [x] and [y] outlive the call. *)
let calls_an_address () =
  let o = Shape.param ~shape:[ Int 5 ] ~name:"O" 0 Int64
  and a = int_param ~name:"A" 1 2
  and f = Shape.param ~shape:[ Int 2 ] ~name:"F" 2 Float32 in
  let table = Ops.v Op.Binary ~arg:(Ops.Bytes "\003\200") in
  let second u = element u (Ops.int 1) in
  let x = Ops.load (first_cell a) [] and y = Ops.load (first_cell f) [] in
  let wide = Ops.int ~dtype:Int64 (1 lsl 40) in
  let call =
    Ops.call
      (Ops.native ~writes:[ 1; 2 ] Ops.Address)
      [
        Called.entry;
        first_cell o;
        first_cell (Ops.after a [ x; y ]);
        first_cell table;
        i32 (-3);
        wide;
        x;
      ]
  in
  let a = Ops.after a [ call ] in
  effect_kernel
    [
      Ops.store (second a) Ops.O.(x + Ops.load (first_cell a) []);
      Ops.store (second (Ops.after f [ call ])) y;
    ]

let writes_by_address () =
  let held = [ (1, int_values [ 5; 0 ]); (2, floats [| 1.5; 0. |]) ] in
  let vars = [ ("entry", Called.called ()) ] in
  match effects_of ~vars calls_an_address held [ 0; 1; 2 ] with
  | [ o; a; f ] ->
      equal (array Dtypes.value) ~msg:"its arguments, and an aligned frame"
        (int_values [ 200; -3; 1 lsl 40; 5; 0 ])
        o;
      equal (array Dtypes.value) ~msg:"integers" (int_values [ 7; 12 ]) a;
      equal (array Dtypes.value) ~msg:"floats" (floats [| 1.5; 1.5 |]) f
  | _ -> assert false

let added_to k inputs expected () =
  writes ~vars:[ ("entry", Called.added ()) ] k inputs expected ()

(* [x_k = A[3k]] over [k < 16], a call that writes each of [A], then [O[k] =
   x_k]. *)
let loads_before_a_call dt () =
  let o = Shape.param ~shape:[ Int 16 ] ~name:"O" 0 dt
  and a = Shape.param ~shape:[ Int 64 ] ~name:"A" 1 dt in
  let xs = List.init 16 (fun k -> Ops.load (element a (Ops.int (3 * k))) []) in
  let call =
    Called.add_one (first_cell (Ops.after a xs)) (64 * Dtype.itemsize dt)
  in
  let o = Ops.after o [ call ] in
  effect_kernel (List.mapi (fun k x -> Ops.store (element o (Ops.int k)) x) xs)

(* [R[k] = k] over a buffer in registers of 4, a call that writes each of [R],
   then [O[k] = R[k]]. *)
let registers_passed_to_a_call () =
  let o = int_param ~name:"O" 0 4 in
  let r = Shape.placeholder ~slot:0 ~addrspace:Reg [ 4 ] Int32 in
  let at u k = element u (Ops.int k) in
  let four f = List.init 4 f in
  let set = Ops.after r (four (fun k -> Ops.store (at r k) (i32 k))) in
  let r = Ops.after r [ Called.add_one (first_cell set) 16 ] in
  effect_kernel (four (fun k -> Ops.store (at o k) (Ops.load (at r k) [])))

(* [A[k] += 0x01010101] over [k < 4], each by a call, the kernel's only
   effects. *)
let calls_in_a_loop () =
  let a = int_param ~name:"A" 0 4 and k = effect_loop 4 0 in
  effect_kernel [ Ops.end_ (Called.add_one (element a k) 4) [ k ] ]

(* [B[i] = i] over an [int64] [i < 4]. *)
let counts_in_int64 () =
  let i = Ops.range ~axis_type:Loop ~dtype:Int64 (Int 4) [ 0 ] in
  let b = int_param ~name:"B" 0 4 in
  effect_kernel [ Ops.end_ (Ops.store (element b i) (Ops.cast i Int32)) [ i ] ]

(* Booleans in storage

   A boolean is a byte that is not 0: whatever bytes storage holds, a load reads
   0 or 1 from them, and a store writes 0 or 1. *)

let bool_param ~name slot n = Shape.param ~shape:[ Int n ] ~name slot Bool
let any_bytes = [ 0; 1; 2; 255; 128; 0; 7; 1 ]
let as_bits = List.map (fun b -> if b = 0 then 0 else 1)

(* [C[i] = int B[i]] and [N[i] = not B[i]] over a weak [i < 8]. *)
let reads_booleans opts () =
  let c = int_param ~name:"C" 0 8
  and n = bool_param ~name:"N" 1 8
  and b = bool_param ~name:"B" 2 8 in
  let i = Ops.range ~axis_type:Weak (Int 8) [ 0 ] in
  let v = element b i in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [
      Ops.end_
        (Ops.group
           [
             Ops.store (element c i) (Ops.cast v Int32);
             Ops.store (element n i) (Ops.logical_not v);
           ])
        [ i ];
    ]

(* [C[0]] counts the bytes of [W], four uint32, that are not 0: each is read
   through a bitcast of [W] to booleans. *)
let reads_bitcast_booleans () =
  let c = int_param ~name:"C" 0 1
  and w = Shape.param ~shape:[ Int 4 ] ~name:"W" 1 Uint32 in
  let i = Ops.range ~axis_type:Weak (Int 16) [ 0 ] in
  let v = Ops.load (element (Ops.bitcast w Bool) i) [] in
  effect_kernel
    [ Ops.store (first_cell c) (Ops.reduce (Ops.cast v Int32) Op.Add [ i ]) ]

(* [N[0] = not B[0]] by a call that is passed both, and [C[0] = int B[1]]. *)
let passes_booleans () =
  let negate =
    let out = bool_param ~name:"out" 0 1 and x = bool_param ~name:"x" 1 1 in
    Ops.sink [ Ops.store (first_cell out) (Ops.logical_not (first_cell x)) ]
  in
  let c = int_param ~name:"C" 0 1
  and n = bool_param ~name:"N" 1 1
  and b = bool_param ~name:"B" 2 2 in
  named_kernel "passes_booleans"
    [
      Ops.call (named "negate" negate) [ first_cell n; first_cell b ];
      Ops.store (first_cell c) (Ops.cast (element b (Ops.int 1)) Int32);
    ]

(* [C[0] = int R[0]], [R] a register of one boolean, set to [B[0]]. *)
let keeps_a_boolean () =
  let c = int_param ~name:"C" 0 1 and b = bool_param ~name:"B" 1 1 in
  let r = Shape.alloc ~slot:2 ~addrspace:Reg [ Int 1 ] Bool in
  let r = Ops.after r [ Ops.store (first_cell r) (first_cell b) ] in
  effect_kernel
    [ Ops.store (first_cell c) (Ops.cast (Ops.load (first_cell r) []) Int32) ]

(* [C[i]] is whether some byte of the row [i] of [B], four of eight, is not 0
   where [op] is the greatest, and whether each is not where it is the
   product. *)
let finds_booleans op opts () =
  let c = int_param ~name:"C" 0 4 and b = bool_param ~name:"B" 1 32 in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int 8) [ 1 ] in
  let v = element b Ops.O.((i * int 8) + j) in
  let some = Ops.cast (Ops.reduce v op [ j ]) Int32 in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ (Ops.store (element c i) some) [ i ] ]

let stored_booleans =
  let negated = List.map (fun b -> 1 - b) (as_bits any_bytes) in
  let reads opts =
    writes (reads_booleans opts)
      [ (2, int_values any_bytes) ]
      [ as_bits any_bytes; negated ]
  in
  let row ~others at v = List.init 8 (fun j -> if j = at then v else others) in
  let finds op rows found =
    let finds opts =
      writes (finds_booleans op opts)
        [ (1, int_values (List.concat rows)) ]
        [ found ]
    in
    [
      test "alone" (finds []);
      test "in lanes of rows" (finds [ upcast 0 4 ]);
      test "in lanes of terms" (finds [ upcast 1 4 ]);
      test "in lanes of both" (finds [ upcast 0 4; upcast 1 4 ]);
      test "with no loop left" (finds [ upcast 1 0 ]);
    ]
  in
  group "booleans in storage, on the host"
    [
      test "a byte that is not 0 reads as true, and true is stored as 1"
        (reads []);
      test "in lanes too" (reads [ upcast 0 4 ]);
      test "through a bitcast of words"
        (writes reads_bitcast_booleans
           [ (1, int_values [ 0x0200ff00; 0; 1; 0x80808080 ]) ]
           [ [ 7 ] ]);
      test "where a call is passed the storage"
        (writes ~on:host_clang passes_booleans
           [ (2, int_values [ 4; 2 ]) ]
           [ [ 1 ]; [ 0 ] ]);
      test "through a register"
        (writes keeps_a_boolean [ (1, int_values [ 255 ]) ] [ [ 1 ] ]);
      group "a loop finds one that is not 0 in each row"
        (let row = row ~others:0 in
         finds Op.Max [ row 0 255; row 8 0; row 7 2; row 3 128 ] [ 1; 0; 1; 1 ]);
      group "a loop finds that none is 0 in each row"
        (let row = row ~others:2 in
         finds Op.Mul [ row 0 255; row 8 0; row 7 0; row 3 0 ] [ 1; 1; 0; 0 ]);
    ]

(* Divisions by 0 of a 64-bit integer held as two words, whose quotient is
   computed a bit at a time. *)
let emulated_by_zero dt =
  let xs = int_samples dt in
  let n = Array.length xs in
  let zeros = Array.make n (`Int Bigint.zero) in
  let ops = Op.[ Div; Mod; Truncdiv; Truncmod ] in
  let at slot = Shape.param ~shape:[ Int n ] slot dt in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let a = element (at 4) i and b = element (at 5) i in
  let k =
    let store slot op = Ops.store (element (at slot) i) (Ops.alu a op [ b ]) in
    effect_kernel [ Ops.end_ (Ops.group (List.mapi store ops)) [ i ] ]
  in
  let without_long =
    Kernel_opts.target_of_cell "EMULATED_DTYPES=long" (Lazy.force host)
  in
  let out = compiled_on Rig.host without_long k [ (4, xs); (5, zeros) ] in
  let value op x =
    match Ops.exec_alu op dt [ (x :> Dtype.const); `Int Bigint.zero ] with
    | #Dtype.value as v -> v
    | `Invalid -> fail "an integer division has a value"
  in
  List.iteri
    (fun slot op ->
      equal ~msg:(Op.name op) (array Dtypes.value)
        (Array.map (value op) xs)
        (List.assoc slot out))
    ops

(* [O[i] = A[i + 2] + 1; B[i + 2] = 9] over [i < 4] upcast whole, where [F[0]]
   is set: it never is, since [A] and [B] hold 4 elements. *)
let past_their_buffers () =
  let o = int_param ~name:"O" 0 4 and b = int_param ~name:"B" 1 4 in
  let a = int_param ~name:"A" 2 4 and f = int_param ~name:"F" 3 1 in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let set = Ops.O.(i32 0 < Ops.load (first_cell f) []) in
  let place = Shape.valid Ops.O.(i + int 2) set in
  let read = Ops.load (element a place) [] in
  weak_kernel
    ~opts:[ upcast 0 4 ]
    [
      Ops.end_
        (Ops.group
           [
             Ops.store (element o i) Ops.O.(read + i32 1);
             Ops.store (element b place) (i32 9);
           ])
        [ i ];
    ]

let hand_written =
  group "hand-written kernels on the host"
    [
      test "a bitcast of a loaded value to a wider type reads its lanes' bits"
        (writes bitcast_widened
           [ (0, int_values [ 1; 2; -3; 4 ]) ]
           [ [ 1; 2; -3; 4 ]; [ (-3 land 0xFFFF) + (4 lsl 16) ] ]);
      test "a bitcast of a value to a narrower type reads its lanes' bits"
        (writes bitcast_narrowed
           [ (0, int_values [ 1; 5 lsl 16 ]) ]
           [ [ 1; 5 lsl 16 ]; [ 5 ] ]);
      test "a value with a shape ordered after a range is read at its lane"
        (fun () ->
          equal
            (list (array Dtypes.value))
            [ [| `Float 0.5 |] ]
            (effects_of shaped_after_range [] [ 0 ]));
      test "a sum of a value with a shape after a store stores once a trip"
        (writes shaped_after_counted
           [ (0, int_values [ 1; 10 ]) ]
           [ [ 1; 10 ]; [ 66 ]; [ 3 ] ]);
      test "upcast lanes whose offset waits on a store read each lane after it"
        (writes upcast_offset_after_store
           [ (1, int_values [ 1; 2; 3; 4 ]) ]
           [ [ 2; 3; 4; 5 ]; [ 1; 2; 3; 4 ]; [ 5 ] ]);
      test "folds keep each operand's store, once"
        (writes fold_of_ordered [ (1, int_values [ 1 ]) ] [ [ 1; 8 ]; [ 0 ] ]);
      test "a fold keeps the store a value is ordered after"
        (writes fold_of_unloaded
           [ (0, int_values [ 3; 0 ]); (1, int_values [ 1 ]) ]
           [ [ 3; 7 ]; [ 0 ] ]);
      test "a simplified read after a store reads the store"
        (writes simplified_read [ (0, int_values [ 3 ]) ] [ [ 7 ]; [ 14 ] ]);
      test "a gate ordered after a store keeps it"
        (writes gate_after_store [ (0, int_values [ 3 ]) ] [ [ 7 ]; [ 1; 1 ] ]);
      test "a stack read at a masked index is 0"
        (writes stack_at_masked
           [ (0, int_values [ 5; 5; 5; 5 ]) ]
           [ [ 7; 7; 0; 0 ] ]);
      cases "a padded value staged in registers holds its padding"
        ~id:(fun ((n, _, _), _) -> string_of_int n)
        [
          ((6, (1, 1), false), [ 3; 5; 2 ]); ((8, (0, 4), true), [ 1; 4; 3; 6 ]);
        ]
        (fun (row, expected) ->
          writes (padded_stage row)
            [ (1, int_values [ 0; 1; 2; 3 ]) ]
            [ expected ] ());
      cases "a read gated before and after a store keeps the store"
        ~id:(fun (f, g) -> Printf.sprintf "%b, %b" f g)
        [ (false, true); (true, false) ]
        (fun (f, g) ->
          let flags = [ Bool.to_int f; Bool.to_int g ] in
          writes gated_before_and_after
            [
              (0, int_values [ -9 ]);
              (1, int_values flags);
              (3, int_values [ 7; 29 ]);
            ]
            [ [ 0 ]; flags; [ 77 ] ] ());
      test "a vector read at a masked index is 0"
        (writes vector_at_masked
           [ (1, int_values [ 1; 2; 3; 4 ]) ]
           [ [ 0; 2; 4; 6; 8; 0 ] ]);
      test "each step reads what the step before stored"
        (writes copies_forward
           [ (0, int_values [ 1; 2; 3; 4; 5 ]) ]
           [ [ 1; 1; 1; 1; 1 ] ]);
      test "an expansion read at an index after a store keeps the store"
        (writes expansion_after_store [] [ [ 1; 7 ] ]);
      test "an index no load reads is loaded" (fun () ->
          Setting.context
            [ B (Setting.check_oob, false) ]
            (writes read_coordinate
               [ (0, int_values [ 2 ]); (2, int_values [ 10; 11; 12 ]) ]
               [ [ 2 ]; [ 12 ] ]));
      cases "an allocation and a buffer of one slot are two registers"
        ~id:(Printf.sprintf "%d elements") [ 1; 4 ] (fun n ->
          writes
            (allocation_beside_buffer n)
            [ (1, iota_values (2 * n)) ]
            [ List.init n (fun i -> (2 * i) + n) ]
            ());
      test "a call of a function at an address keeps what the kernel holds"
        writes_by_address;
      cases "what is loaded before a call of an address that writes it is kept"
        ~id:(Format.asprintf "%a" Dtype.pp)
        Dtype.[ Uint8; Uint16; Float32 ]
        (fun dt ->
          let value n : Dtype.value =
            if Dtype.is_float dt then `Float (Float.of_int n)
            else `Int (Bigint.of_int n)
          in
          let values n f = Array.init n (fun k -> value (f k)) in
          match
            effects_of
              ~vars:[ ("entry", Called.added ()) ]
              (loads_before_a_call dt)
              [ (1, values 64 succ) ]
              [ 0 ]
          with
          | [ o ] ->
              equal (array Dtypes.value) (values 16 (fun k -> (3 * k) + 1)) o
          | _ -> assert false);
      test "a call of an address writes the registers it is passed"
        (added_to registers_passed_to_a_call []
           [ List.init 4 (fun k -> 0x01010101 + k) ]);
      test "a loop whose only effect is a call of an address runs each step"
        (added_to calls_in_a_loop
           [ (0, int_values [ 0; 1; 2; 3 ]) ]
           [ List.init 4 (fun k -> 0x01010101 + k) ]);
      test "a loop counted in int64 runs each of its steps"
        (writes counts_in_int64 [] [ [ 0; 1; 2; 3 ] ]);
      cases "an emulated 64-bit division by 0 is 0, its remainder the dividend"
        ~id:Dtype.name [ Dtype.Int64; Uint64 ] emulated_by_zero;
      test "a table read at two ranges reads each element"
        (writes table_two_axes [] [ [ 1; 2; 3; 4 ] ]);
      test "a table's trailing index is read beside a store"
        (writes table_ordered_axis
           [ (0, int_values [ 0; 1 ]) ]
           [ [ 1; 1 ]; [ 4 ] ]);
      test "a table read at a row, then a lane, reads the element"
        (writes table_row_then_lane
           [ (0, int_values [ 1; 0 ]) ]
           [ [ 1; 0 ]; [ 3 ] ]);
      test "a lane of stored lanes is read after its store"
        (writes lane_of_stored [] [ [ 7; 9; 7 ] ]);
      test "lanes read at a range are read after their stores"
        (writes lanes_of_stored [] [ [ 7; 9; 11; 13; 7; 9 ] ]);
      test "code whose value is a vector stores each of its lanes"
        (writes ~on:host_clang reversed_by_code
           [ (0, int_values [ 0; 1; 2; 3 ]) ]
           [ [ 3; 2; 1; 0 ] ]);
      test "a shrink whose start waits on a store reads after it"
        (writes shrink_after_store [] [ [ 7 ]; [ 7 ] ]);
      (* an ungated back edge of the padding would loop forever: the limit fails
         the case by name *)
      cases "a padded range's padding stores nothing" ~id:fst padded_stores
        (fun (_, store) -> writes (padded_steps store) [] [ [ 3 ] ] ());
      test "an access outside its buffer, whose gate never holds, does nothing"
        (writes past_their_buffers
           [ (2, int_values [ 5; 6; 7; 8 ]) ]
           [ [ 1; 1; 1; 1 ]; [ 0; 0; 0; 0 ] ]);
      test "a sum is the index of a load"
        (writes sum_as_index
           [ (1, int_values [ 1; 2 ]); (2, int_values [ 10; 20; 30; 40 ]) ]
           [ [ 40 ] ]);
      test "a sum over a range of one trip is its source"
        (writes one_trip_sum [ (1, int_values [ 2; 3 ]) ] [ [ 3 ] ]);
      test "a loop waiting on a load stores after it"
        (writes (snapshot ~counted:true)
           [ (0, int_values [ 5; 0 ]) ]
           [ [ 9; 5 ] ]);
      test "a loop whose bound waits on a load stores after it"
        (writes (snapshot ~counted:false)
           [ (0, int_values [ 5; 0 ]) ]
           [ [ 9; 5 ] ]);
      test "a store before a loop of no trip runs"
        (writes before_empty_loop [] [ [ 8 ]; [ 0 ] ]);
    ]

(* The lanes of a value, each read from the value it views, in the flat order of
   the view's shape. A window is read by an index, which the movement rules move
   through it: its start is a load from a storage state, whose store is gated by
   [r % 4] where [r < 4]. Rebuilt, the store would define the storage a second
   time, so every lane holds the state as it is. *)
let lanes_of_views =
  let mops u =
    Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
      (After_sources Prepare.pm_mops)
  in
  let ints n =
    Shape.stack (List.init n (fun i -> Ops.cast (Ops.int i) Int32))
  in
  let lane v i = Ops.nth v i in
  let windowed () =
    let open Ops.O in
    let buf = Ops.new_buffer ~slot:2 "CPU" 4 Int32 in
    let r = Ops.range ~axis_type:Loop (Int 8) [ 2 ] in
    let gated = Shape.valid (r % Ops.int 4) (r < Ops.int 4) in
    let store = Ops.store (Ops.index buf [ gated ]) (Ops.cast r Int32) in
    let state = Ops.after buf [ Ops.end_ store [ r ] ] in
    let start = Ops.cast (Ops.index state [ Ops.int 0 ]) Weak_int in
    let x = Shape.param ~device:"CPU" ~shape:[ Int 8 ] 1 Float32 in
    let window =
      Shape.shrink x [ Some (Sym start, Shape.Sint.(Sym start + Int 4)) ]
    in
    List.iter
      (fun lane ->
        let states =
          List.filter
            (fun u -> Ops.op u = After)
            (Ops.toposort ~calls:Enter lane)
        in
        equal (list Uops.uop) [ state ] states)
      (List.map mops (Codegen.index_lanes window))
  in
  group "index_lanes"
    [
      test "a permutation's lanes are its source's, in its own order" (fun () ->
          let v = ints 8 in
          let cube = Shape.reshape v [ Int 2; Int 2; Int 2 ] in
          equal (list Uops.uop)
            (List.map (lane v) [ 0; 4; 1; 5; 2; 6; 3; 7 ])
            (Codegen.index_lanes (Shape.permute cube [ 1; 2; 0 ])));
      test "an expansion repeats the lanes" (fun () ->
          let v = ints 2 in
          equal (list Uops.uop)
            (List.map (lane v) [ 0; 1; 0; 1; 0; 1 ])
            (Codegen.index_lanes (Shape.expand v [ Int 3; Int 2 ])));
      test "a value of size 0 has no lane" (fun () ->
          let x = Shape.param ~device:"CPU" ~shape:[ Int 0; Int 2 ] 1 Float32 in
          equal (list Uops.uop) [] (Codegen.index_lanes x));
      test "a window's lanes hold the state its start loads as it is" windowed;
      test "a lane that a pad places is zero" (fun () ->
          let x = Shape.param ~device:"CPU" ~shape:[ Int 2 ] 1 Float32 in
          let rows = Shape.expand x [ Int 2; Int 2 ] in
          let padded = Shape.pad rows [ Some (Int 1, Int 2); None ] in
          let value lane =
            Tensors.eval
              ~buffers:[ (1, [| `Float 5.; `Float 6. |]) ]
              (mops lane)
          in
          equal
            (list (array Dtypes.const))
            (List.map
               (fun f -> [| `Float f |])
               [ 0.; 0.; 5.; 6.; 5.; 6.; 0.; 0.; 0.; 0. ])
            (List.map value (Codegen.index_lanes padded)));
    ]

let () =
  Disk_cache.play (("breaking graph", lowers_a_breaking_graph) :: parts);
  exit
    (Workers.run ~preferred:3 ~one_domain:true "Tolk.Codegen"
       (recorded_outputs
       @ [
           (* full_rewrite_to_sink: what a lowered kernel computes *)
           stages;
           values;
           whole_graphs;
           few_trips_tests;
           variable_sizes;
           tensor_cores_on_cuda;
           group "tensor cores on each GPU" (List.map cores_on Gpus.kinds);
           tensor_cores_by_hand;
           accumulators;
           bfloat16_vectors_on_cuda;
           grouped_on_cuda;
           emulated_vectors_on_cuda;
           byte_assemblies_on_cuda;
           words_on_cuda;
           claims;
           lowering_claims;
           lanes;
           invalid_lanes;
           shared_ranges;
           read_places;
           odd_accumulators;
           unselected_sum;
           weak_max;
           weak_reduces;
           weak_sum_indexes;
           weak_stage;
           shared_places;
           vectors;
           Gated_loads.law;
           Gated_loads.on_amd;
           signed_zeros;
           cut_arange;
           nan_constants;
           bfloat16_casts;
           half_casts;
           long_casts;
           fp8_casts;
           fp8_products;
           test "a selection between bfloat16 vectors takes each lane's arm"
             selects_bfloat16_lanes;
           test
             "a gated bfloat16 load takes its alternative where its gate is \
              false"
             takes_bfloat16;
           square_wrapping;
           int_powers;
           pow_prop;
           stacks;
           (* its effects *)
           effects;
           folded_effects;
           lane_sums;
           stores_before;
           stored_booleans;
           hand_written;
           counted_once;
           weak_ranges;
           lanes_and_threads;
           (* its optimisations *)
           Golden.text "plans.golden" plans;
           beam_search;
           fixed_threads;
           lowering;
           grouped_sums;
           reduces_under_gates;
           memory_bounds;
           loaded_bounds_stay_one;
           threads_of_workgroups;
           map_threads;
           test "a head transpose's lid.x threads store 16 bytes together"
             transpose_lanes;
           (* host blocks, settings, checks, multiply-adds, raises *)
           blocks;
           counted_beside_host_blocks;
           divisions;
           range_shrinking;
           stored_nowhere;
           read_for_no_store;
           length_of_no_store;
           nests_store "instructions" Run.instructions;
           nests_store "Clang" Run.clang;
           counts_trips_of_two "instructions" Run.instructions;
           counts_trips_of_two "Clang" Run.clang;
           keeps_a_range_apart "instructions" Run.instructions;
           keeps_a_range_apart "Clang" Run.clang;
           loops_in_turn "instructions" Run.instructions;
           loops_in_turn "Clang" Run.clang;
           after_idle_stores "instructions" Run.instructions;
           after_idle_stores "Clang" Run.clang;
           trips_run_in_turn "instructions" Run.instructions;
           trips_run_in_turn "Clang" Run.clang;
           specification;
           multiply_adds;
           narrow_multiply_adds;
           without_elementwise;
           kernel_information;
           (* line_rewrite, pm_linearize_cleanups *)
           line_rewrites;
           gated_loads;
           gated_stores;
           cleanups;
           (* to_program *)
           programs;
           caching;
           sharing;
           on_disk;
           launches;
           calls;
           diagnostics;
           compilers;
           (* linearize, compile *)
           linearizing;
           in_instructions;
           (* index_lanes *)
           lanes_of_views;
         ]))
