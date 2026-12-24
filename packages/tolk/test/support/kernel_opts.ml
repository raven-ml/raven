open Tolk

(* Optimisations *)

let opt =
  Windtrap.Testable.make ~pp:Opt.pp ~equal:( = )
  |> Windtrap.Testable.with_compare Opt.compare

let target_of_cell = function
  | "AxisType.UPCAST" -> Opt.Upcast
  | "AxisType.LOCAL" -> Local
  | t -> failwith ("no split target " ^ t)

let bool_of_cell = function
  | "True" -> true
  | "False" -> false
  | b -> failwith ("no boolean " ^ b)

let opt_of_cell s =
  let fail () = failwith ("no optimisation " ^ s) in
  match
    Scanf.sscanf s "Opt(op=OptOps.%[A-Z], axis=%d, arg=%[^\n]"
      (fun op axis arg -> (op, axis, String.sub arg 0 (String.length arg - 1)))
  with
  | exception (Scanf.Scan_failure _ | End_of_file | Invalid_argument _) ->
      fail ()
  | op, axis, arg -> (
      let args =
        if String.starts_with ~prefix:"(" arg then
          String.sub arg 1 (String.length arg - 2)
          |> String.split_on_char ',' |> List.map String.trim
        else [ arg ]
      in
      let int = int_of_string in
      match (op, args) with
      | "TC", [ s; o; u ] ->
          Opt.Tc { axis; tc_select = int s; tc_opt = int o; use_tc = int u }
      | "SPLIT", [ a; t ] ->
          Split { axis; amount = int a; target = target_of_cell t; top = false }
      | "SPLIT", [ a; t; b ] ->
          Split
            {
              axis;
              amount = int a;
              target = target_of_cell t;
              top = bool_of_cell b;
            }
      | "PADTO", [ a ] -> Padto { axis; amount = int a }
      | "SWAP", [ w ] -> Swap { axis; with_axis = int w }
      | _ -> fail ())

(* Each optimisation of a tuple starts with "Opt(" and ends at its matching
   parenthesis. *)
let opts_of_cell s =
  let n = String.length s in
  if n < 2 || s.[0] <> '(' || s.[n - 1] <> ')' then
    failwith ("no tuple of optimisations " ^ s);
  let rec close i depth =
    if i >= n then failwith ("unbalanced optimisations " ^ s)
    else
      match s.[i] with
      | '(' -> close (i + 1) (depth + 1)
      | ')' -> if depth = 1 then i else close (i + 1) (depth - 1)
      | _ -> close (i + 1) depth
  in
  let rec opts i =
    match String.index_from_opt s i 'O' with
    | None -> []
    | Some start ->
        let stop = close (String.index_from s start '(') 0 in
        opt_of_cell (String.sub s start (stop - start + 1)) :: opts (stop + 1)
  in
  opts 1

(* Settings *)

let pairs_of_cell s =
  String.split_on_char ' ' s
  |> List.filter (( <> ) "")
  |> List.map (String.split_on_char '=')

let settings_of_cell s =
  let setting = function
    | [ ("TC" | "TC_OPT" | "EMULATED_DTYPES"); _ ] -> None
    | [ "ALLOW_TF32"; v ] ->
        Some (Setting.B (Setting.allow_tf32, int_of_string v <> 0))
    | [ "NOOPT"; v ] -> Some (B (Setting.noopt, int_of_string v <> 0))
    | pair -> failwith ("no setting " ^ String.concat "=" pair)
  in
  Setting.B (Setting.allow_fp8_core, true)
  :: List.filter_map setting (pairs_of_cell s)

(* Renderers *)

let rebuilt ?name ?registers ?private_max ?has_shared ?staging ?tensor_cores
    ?units ?in_flight ?native ?render (r : Renderer.t) =
  let or_own given own = Option.value given ~default:own in
  Renderer.v ~name:(or_own name r.name) ~suffix:r.suffix
    ~supports_float4:r.supports_float4 ~half8:r.half8 ~byte_words:r.byte_words
    ~full_rate_subnormals:r.full_rate_subnormals
    ?registers:(or_own registers r.registers)
    ?thread_registers:r.thread_registers
    ?private_max:(or_own private_max r.private_max)
    ~vector_lanes:r.vector_lanes ~has_local:r.has_local
    ~has_shared:(or_own has_shared r.has_shared)
    ~global_max:r.global_max ~local_max:r.local_max
    ~local_threads_max:r.local_threads_max ~simd_threads:r.simd_threads
    ?global_prod_max:r.global_prod_max ~shared_max:r.shared_max
    ~staging:(or_own staging r.staging)
    ~tensor_cores:(or_own tensor_cores r.tensor_cores)
    ~per_byte_first:r.per_byte_first ~core_threads:r.core_threads
    ~stream_threads:r.stream_threads ~local_workgroups:r.local_workgroups
    ~units:(or_own units r.units)
    ~in_flight:(or_own in_flight r.in_flight)
    ~l2:r.l2 ?seeds:r.seeds ~extra_matcher:r.extra_matcher
    ~launch_members:r.launch_members ~launch_args:r.launch_args
    ~launch_locals:r.launch_locals ~packed_args:r.packed_args
    ~operations:r.operations ~native:(or_own native r.native) ~fma:r.fma
    ~render:(or_own render r.render) ~output:r.output r.target

let unstaged (r : Renderer.t) =
  rebuilt
    ~name:(r.name ^ " without staging")
    ~staging:Direct ~private_max:None r

let target_of_cell s r =
  let under r = function
    | [ "TC"; "0" ] -> rebuilt ~tensor_cores:[] r
    | [ "TC_OPT"; "2" ] -> r
    | [ (("TC" | "TC_OPT") as name); v ] ->
        failwith (Printf.sprintf "no target of %s=%s" name v)
    | [ "EMULATED_DTYPES"; names ] ->
        let named =
          List.map
            (fun n -> Result.get_ok (Dtype.of_string n))
            (String.split_on_char ',' names)
        in
        let lacks =
          if Dtype.mem Dtype.Int64 named then Dtype.Uint64 :: named else named
        in
        rebuilt ~native:(fun dt -> r.native dt && not (Dtype.mem dt lacks)) r
    | _ -> r
  in
  match pairs_of_cell s with
  | [] -> r
  | pairs ->
      let r = List.fold_left under r pairs in
      rebuilt ~name:(r.name ^ " " ^ s) r

let renderer_of_row cell =
  let device = cell "device" and arch = cell "arch" in
  let tensor_cores =
    match device with
    | "METAL" -> Tc.metal
    | "CUDA" | "NV" -> Tc.cuda arch
    | "AMD" -> Tc.amd arch
    | _ -> []
  in
  if List.length tensor_cores <> int_of_string (cell "tensor_cores") then
    failwith ("the tensor cores of " ^ device ^ " " ^ arch ^ " differ in number");
  let registers =
    match String.split_on_char 'x' (cell "registers") with
    | [ count; bytes ] ->
        let file = Cpu_arch.registers (Cpu_arch.of_string arch) in
        let chains = Option.bind file (fun f -> f.Renderer.chains) in
        Some
          {
            Renderer.count = int_of_string count;
            bytes = int_of_string bytes;
            chains;
          }
    | _ -> None
  in
  let optional name =
    match cell name with
    | exception Invalid_argument _ -> None
    | "" -> None
    | n -> Some (int_of_string n)
  in
  (* The threads of a SIMD group and the most a workgroup holds: a CUDA warp's
     32 and block's 1024, an AMD wave's 64 on gfx9 and 32 from gfx10 in a
     workgroup of 1024 (HIP's [warpSize] and hardware features), a Metal SIMD
     group's 32 in a threadgroup of 1024 from Apple family 4, and one thread on
     the host. *)
  let simd_threads, local_threads_max =
    match device with
    | "CPU" -> (1, 1)
    | "AMD" when String.starts_with ~prefix:"gfx9" arch -> (64, 1024)
    | _ -> (32, 1024)
  in
  Renderer.v ?registers ~simd_threads ~local_threads_max
    ?per_byte_first:(optional "per_byte_first")
    ?core_threads:(optional "core_threads")
    ?stream_threads:(optional "stream_threads")
    ?thread_registers:(optional "thread_registers")
    ?units:(optional "units")
    ~has_local:(bool_of_cell (cell "has_local"))
    ~has_shared:(bool_of_cell (cell "has_shared"))
    ~shared_max:(int_of_string (cell "shared_max"))
    ~tensor_cores
    { Helpers.Target.empty with device; arch }

(* Writes *)

let inputs k =
  let contents (p : Ops.param_arg) size =
    Array.init size (fun i ->
        if Dtype.is_bool p.dtype then `Bool (i mod 2 = 0)
        else if Dtype.is_float p.dtype then `Float (Float.of_int (i mod 3))
        else `Int (Bigint.of_int (i mod 3)))
  in
  Ops.toposort ~calls:Enter k
  |> List.filter_map (fun u ->
      match (Ops.op u, Ops.arg u) with
      | Op.Param, Param ({ slot; _ } as p) when slot >= 0 && Shape.max_shape u <> []
        ->
          Some (slot, contents p (Shape.max_numel u))
      | _ -> None)
  |> List.sort_uniq (fun (s0, _) (s1, _) -> Int.compare s0 s1)

let variables k =
  List.map
    (fun v ->
      match Ops.vmax v with
      | `Int z -> (Ops.expr v, Bigint.to_int z)
      | _ -> invalid_arg ("variable " ^ Ops.expr v ^ " is no integer"))
    (Shape.variables k)

(* Each scalar parameter's slot, bound to its greatest value. *)
let scalars k =
  Ops.toposort ~calls:Enter k
  |> List.filter_map (fun u ->
      match (Ops.op u, Ops.arg u) with
      | Op.Param, Param { slot; _ } when slot >= 0 && Shape.max_shape u = [] ->
          Some (slot, Ops.vmax u)
      | _ -> None)
  |> List.sort_uniq (fun (s0, _) (s1, _) -> Int.compare s0 s1)

let writes k =
  let vars = List.map (fun v -> (Ops.expr v, Ops.vmax v)) (Shape.variables k) in
  Interpreter.writes ~vars ~params:(scalars k) ~buffers:(inputs k) k

let close_values v0 v1 =
  match (v0, v1) with
  | `Float f0, `Float f1 ->
      Float.equal f0 f1
      || Float.abs (f0 -. f1) <= 1e-5 *. Float.max (Float.abs f0) (Float.abs f1)
  | v0, v1 -> Windtrap.Testable.equal Dtypes.value v0 v1

let write =
  let pp ppf (slot, i, v) =
    Format.fprintf ppf "slot %d [%d] = %a" slot i
      (Windtrap.Testable.pp Dtypes.value)
      v
  in
  Windtrap.Testable.make ~pp ~equal:(fun (s0, i0, v0) (s1, i1, v1) ->
      s0 = s1 && i0 = i1 && close_values v0 v1)
