(* Tests of Tolk.Jit: the schedules tinygrad captures from the functions its
   tests jit, lowered as recorded, and the laws of a lowering over those
   captures and over drawn ones: its replays leave what the captured schedule
   leaves when it runs unplanned, whatever the inputs and variables; its memory
   plan never places a held buffer or an input in an arena; and it is
   deterministic. *)

open Windtrap
open Tolk
module Engine = Tolk_engine

let uop = Uops.uop
let plain f = Setting.context [ B (Setting.no_color, true) ] f

let param_arg u =
  match Ops.arg u with
  | Param p -> p
  | _ -> invalid_arg "storage has a parameter argument"

let device_name u =
  match (param_arg u).device with
  | Some d -> d
  | _ -> invalid_arg "storage on one device"

(* Buffers, and the allocations a lowering makes of the arenas it plans. *)
let storage u =
  List.filter
    (fun n -> Ops.op n = Buffer || Ops.op n = Alloc)
    (Ops.toposort ~calls:Skip u)

(* The parameters of a lowered schedule that each run binds: those its calls
   take. *)
let parameters u =
  List.sort_uniq Ops.compare
    (List.filter
       (fun n -> Ops.op n = Param && (param_arg n).slot >= 0)
       (Ops.toposort ~calls:Skip u))

(* The variables the calls of a schedule read, with their bounds. *)
let variables linear =
  List.sort_uniq compare
    (List.filter_map
       (fun n ->
         match Ops.arg n with
         | Param
             { name = Some v; addrspace = Alu; vmin_vmax = Some (lo, hi); _ } ->
             Some (v, (Dtype.Value.to_int lo, Dtype.Value.to_int hi))
         | _ -> None)
       (Ops.toposort ~calls:Enter linear))

(* The captured schedule [linear] over what its replays give it: an input is the
   parameter of its slot, a held buffer the extern after the inputs', any other
   buffer storage the schedule makes, and each variable [input_vars] names is
   unbound. *)
let replayable ?(input_vars = []) ~held ~inputs linear =
  let slots = Ops.Tbl.create 16 in
  let first_held = List.length inputs in
  List.iteri
    (fun i u -> Ops.Tbl.replace slots u (Shape.as_extern u (first_held + i)))
    held;
  List.iteri (fun i u -> Ops.Tbl.replace slots u (Shape.param_like u i)) inputs;
  let given u =
    match Ops.Tbl.find_opt slots u with
    | Some slot -> Some (u, slot)
    | None when Ops.op u = Buffer -> Some (u, Ops.replace ~op:Op.Alloc u)
    | None when Shape.is_bound_var u && List.mem_assoc (Ops.expr u) input_vars
      ->
        Some (u, Shape.unbound u)
    | None -> None
  in
  Ops.substitute ~calls:Skip ~pass:Once linear
    (List.filter_map given (Ops.toposort ~calls:Skip linear))

(* [linear] lowered, its held buffers bound, as a link takes it. *)
let lowered ?input_vars ~targets ~held ~inputs linear =
  Schedule.bind_externs
    (Array.of_list (inputs @ held))
    (Jit.jit_lower ~targets (replayable ?input_vars ~held ~inputs linear))

(* The laws, for a captured schedule [captured] holding [held] and reading
   [inputs], and its lowering [lowered]. *)

(* The storage [lowered] reaches is the storage [captured] reaches that it holds
   and that is no input, and arenas, which [captured] does not reach. *)
let plans_around ~held ~inputs captured lowered =
  let reached = storage captured in
  let kept =
    List.filter (fun b -> List.memq b held && not (List.memq b inputs)) reached
  in
  let arenas, rest =
    List.partition (fun b -> not (List.memq b reached)) (storage lowered)
  in
  equal (slist uop Ops.compare) kept rest;
  arenas

(* The [i]th input is the parameter of slot [i] if [captured] reaches it, and no
   other parameter is bound. *)
let binds_inputs ~inputs captured lowered =
  let reached = storage captured in
  equal (slist uop Ops.compare)
    (List.concat
       (List.mapi
          (fun i u ->
            if List.memq u reached then [ Shape.param_like u i ] else [])
          inputs))
    (parameters lowered)

let lowers_the_same lower = equal uop (lower ()) (lower ())

(* Replays

   A captured schedule runs unplanned, compiled as it is and linked with its
   held buffers and inputs bound; its lowering is linked with its held buffers
   bound and runs with its inputs in their slots. A replay is runs in turn, each
   [(seed, vars)], as the calls of a jitted function are: the first starts from
   the contents its seed draws for each held buffer and input, and each later
   one from what the runs before it left, with new inputs drawn from its seed.
   It is observed by what the held buffers and inputs hold after the last
   run. *)

type replay = (int * (string * int) list) list -> Dtype.value array list

let element dtype k : Dtype.value =
  if Dtype.is_float dtype then `Float (float_of_int k)
  else if Dtype.equal dtype Bool then `Bool (k > 0)
  else if Dtype.is_unsigned dtype then `Int (Bigint.of_int (k + 3))
  else `Int (Bigint.of_int k)

let start seed u =
  Array.init (Shape.max_numel u) (fun j ->
      element (Ops.dtype u)
        ((((j * 7) + ((param_arg u).slot * 3) + seed) mod 11) - 3))

(* The held buffers and inputs of [captured], each with a buffer of its
   device. *)
let observed ~devices ~held ~inputs captured =
  let reached = storage captured in
  List.map
    (fun u ->
      (u, Run.buffer (devices (device_name u)) (Ops.dtype u) (start 0 u)))
    (List.sort_uniq Ops.compare
       (inputs @ List.filter (fun b -> List.memq b reached) held))

let replay ~inputs bufs run : replay =
 fun runs ->
  List.iteri
    (fun k (seed, vars) ->
      List.iter
        (fun (u, b) ->
          if k = 0 || List.memq u inputs then
            Rig.Buffer.copy
              ~src:(Run.buffer Rig.host (Ops.dtype u) (start seed u))
              ~dst:b)
        bufs;
      run vars)
    runs;
  List.map (fun (u, b) -> Run.values (Ops.dtype u) b) bufs

let unplanned ~devices ~held ~inputs captured =
  let bufs = observed ~devices ~held ~inputs captured in
  let s =
    Engine.link ~devices ~bound:bufs
      (plain (fun () ->
           Compile.compile_linear
             ~targets:(fun n -> Run.target (devices n))
             captured))
  in
  replay ~inputs bufs (fun vars -> Engine.run ~vars s [||])

let replayed ~devices ~held ~inputs captured lowered =
  let bufs = observed ~devices ~held ~inputs captured in
  let reached = storage lowered in
  let bound = List.filter (fun (u, _) -> List.memq u reached) bufs in
  let slots =
    Array.of_list (List.map (fun u -> Some (List.assq u bufs)) inputs)
  in
  let s = Engine.link ~devices ~bound lowered in
  replay ~inputs bufs (fun vars -> Engine.run ~vars s slots)

let contents = list (array Dtypes.value)

(* Recorded captures

   A case's goldens are its captured schedule, the sink of the buffers the
   capture holds and that of its inputs, in the order of their slots, and its
   lowering, for x86_64 on the host, PYTHON, a host device that holds Python's
   data, and CPU:1 to CPU:3, each program without its code. *)

let captured case = Golden.sink (case ^ ".golden")
let held case = Ops.src (Golden.sink (case ^ "_held.golden"))
let inputs case = Ops.src (Golden.sink (case ^ "_inputs.golden"))

let recorded_target =
  { Helpers.Target.empty with device = "CPU"; arch = "x86_64,x86-64-v3" }

(* The variables a capture binds, with their values. *)
let capture_binding case =
  let row =
    List.find (fun cell -> cell "case" = case) (Golden.rows "captures.golden")
  in
  if row "vars" = "-" then []
  else
    List.map
      (fun w ->
        match String.split_on_char '=' w with
        | [ v; x ] -> (v, int_of_string x)
        | _ -> invalid_arg ("no binding " ^ w))
      (String.split_on_char ' ' (row "vars"))

(* The cases whose kernels read runs that start elsewhere than they assume,
   since tinygrad's take every buffer to start on 16 bytes. *)
let off_start = [ "input_view"; "planned_view_read" ]

(* [plain f], for the kernels of [case]. tolk refuses to compile those of
   {!off_start}, which compile unchecked here, for a host, whose vectors load
   from any element. *)
let compiling case f =
  let unchecked = List.mem case off_start in
  let settings = if unchecked then [ Setting.B (Setting.spec, 0) ] else [] in
  Setting.context settings (fun () -> plain f)

(* The captured schedule of [case], lowered for [targets], by default the
   recorded target. *)
let lowering ?(targets = fun _ -> recorded_target) case =
  lowered ~input_vars:(capture_binding case) ~targets ~held:(held case)
    ~inputs:(inputs case) (captured case)

(* {!lowering}, compiled as the case asks. *)
let lower ?targets case = compiling case (fun () -> lowering ?targets case)

(* The cases of tinygrad's jit tests, by the file they come from. *)

let test_jit =
  [
    "input_view";
    "chain_of_three";
    "add";
    "assign";
    "assign_int8";
    "copyin";
    "clone";
    "transfers";
    "several_devs";
    "view_bitcast";
    "multiple_outputs";
    "weight";
    "assign_input";
    "lazy_grad";
    "copy_inside";
    "weights_copy";
    "weights_independent_copy";
    "weights_kernel";
    "held_constant";
    "accumulator";
    "planned_view_read";
    "setitem_after_assign";
    "split_simple";
    "split_cpu";
    "split_cpu_several";
    "split_multidev";
    "split_multidev_xfer";
    "split_multidev_copy";
  ]

let test_jit_cases =
  [ "explicit"; "implicit_input"; "implicit_output"; "implicit_io" ]

let test_jit_footguns =
  [
    "sum";
    "two_kernels";
    "cat_window";
    "shift_window";
    "slice_assign";
    "masked_select";
    "nonzero";
  ]

let test_symbolic_jit =
  [
    "plus1";
    "inner_bound_var_view";
    "plus1_pad_view";
    "plus1_pad";
    "symbolic_add";
    "symbolic_matmul";
    "mixed_with_no_symbol_kernel";
    "symbolic_attention";
    "cat_dim0";
    "cat_dim1";
    "cat_dim0_two_vars";
    "cat_dim1_two_vars";
    "two_vars_plus1_ij";
    "two_vars_plus1_ji";
    "symbolic_shrink";
    "symbolic_slice";
    "slice_var_shape";
    "ones_sum";
    "mean";
    "mean0";
    "mean1";
    "mean_2d";
    "mean_2d0";
    "mean_2d1";
    "var";
    "var0";
    "var1";
    "var_2d";
    "var_2d0";
    "var_2d1";
  ]

let cases = test_jit @ test_jit_cases @ test_jit_footguns @ test_symbolic_jit

(* [claim] of each case, a test named after it. *)
let per_case claim f =
  group claim (List.map (fun case -> test case (fun () -> f case)) cases)

(* A capture binds the variables its calls read. *)
let captures =
  group "captures › bind the variables their calls read, as their golden states"
    [
      Golden.cases "captures.golden" (fun cell ->
          let names =
            if cell "vars" = "-" then []
            else
              List.map
                (fun w -> List.hd (String.split_on_char '=' w))
                (String.split_on_char ' ' (cell "vars"))
          in
          equal (list string) names
            (List.map fst (variables (captured (cell "case")))));
    ]

let lowers_as_recorded case =
  Golden.graph (case ^ "_lowered.golden") (fun () ->
      compiling case (fun () ->
          Uops.without_code
            (Jit.jit_lower
               ~targets:(fun _ -> recorded_target)
               (replayable ~input_vars:(capture_binding case) ~held:(held case)
                  ~inputs:(inputs case) (captured case)))))

let recorded =
  group "jit_lower"
    [
      group "lowers each recorded capture as its golden states"
        (List.map lowers_as_recorded cases);
      per_case
        "makes each input of a recorded capture the parameter of its slot"
        (fun case ->
          binds_inputs ~inputs:(inputs case) (captured case) (lower case));
      per_case
        "places no held buffer or input of a recorded capture in an arena"
        (fun case ->
          ignore
            (plans_around ~held:(held case) ~inputs:(inputs case)
               (captured case) (lower case)));
      per_case "lowers a recorded capture the same twice" (fun case ->
          lowers_the_same (fun () -> lower case));
      Windtrap.cases
        "refuses a recorded capture whose kernels read runs that start \
         elsewhere than they assume"
        ~id:Fun.id off_start (fun case ->
          raises_match (Exn.invalid_arg ~sub:"its parameter assumes a start")
            (fun () -> lowering case));
    ]

(* Replays of recorded captures

   A case replays on the host and software devices, PYTHON being the host, with
   each variable over the values tinygrad's tests replay it with, the capture's
   binding first. *)

let on_memory = function
  | "PYTHON" -> Rig.host
  | name -> List.assoc name (Run.devices ())

(* The values tinygrad's tests replay each variable with. *)
let replayed_values = [ ("i", (1, 4)); ("j", (2, 4)); ("pos", (0, 3)) ]

let bindings case =
  List.fold_right
    (fun (v, _) acc ->
      let lo, hi = List.assoc v replayed_values in
      Gen.map
        (fun (x, rest) -> (v, x) :: rest)
        (Gen.pair (Gen.int_range lo hi) acc))
    (variables (captured case))
    (Gen.constant [])

let pp_run ppf (seed, vars) =
  Format.fprintf ppf "seed %d%a" seed
    (Format.pp_print_list (fun ppf (v, x) -> Format.fprintf ppf " %s=%d" v x))
    vars

let pp_runs =
  Format.pp_print_list ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ") pp_run

let replays_what_its_capture_leaves case =
  let replays =
    lazy
      (let held = held case and inputs = inputs case and c = captured case in
       let lowered = lower ~targets:(fun n -> Run.target (on_memory n)) case in
       ( compiling case (fun () -> unplanned ~devices:on_memory ~held ~inputs c),
         replayed ~devices:on_memory ~held ~inputs c lowered ))
  in
  prop ~count:10
    ~examples:[ [ (0, capture_binding case) ] ]
    case
    (Gen.with_pp pp_runs
       (Gen.list ~size:(Gen.int_range 1 3) (Gen.pair Gen.nat (bindings case))))
    (fun runs ->
      let unplanned, replayed = Lazy.force replays in
      equal contents (unplanned runs) (replayed runs))

let replays =
  group
    "jit_lower › a lowering of a recorded capture replays what the capture \
     leaves, run unplanned"
    (List.map replays_what_its_capture_leaves cases)

(* Drawn captures

   A drawn capture is a schedule of calls over buffers of four or seventy
   floats, each on the host or on the software device CPU:1, with compiled
   kernels. Its first buffers are inputs and the next constants, which the
   capture holds; no call writes either. Each call writes a buffer it does not
   read, new or written by an earlier call: a kernel on one device adds one to a
   buffer, or adds two, or a copy moves a buffer to the other device. It holds
   the last buffer written, and those its draw keeps. *)

type call = Inc of int * int | Add of int * int * int | Copy of int * int

(* A buffer's device and number of floats. *)
type kind = string * int

let other = function "CPU" -> "CPU:1" | _ -> "CPU"

type drawn = {
  kinds : kind array; (* Of each buffer, by number. *)
  n_inputs : int;
  n_constants : int;
  calls : call list; (* Each writing its first buffer. *)
  kept : int list; (* The held buffers that calls write. *)
}

let pp_drawn ppf d =
  let b ppf i = Format.fprintf ppf "b%d" i in
  let buffers = Format.pp_print_list ~pp_sep:Format.pp_print_space b in
  let call ppf = function
    | Inc (d, s) -> Format.fprintf ppf "%a := %a + 1" b d b s
    | Add (d, s0, s1) -> Format.fprintf ppf "%a := %a + %a" b d b s0 b s1
    | Copy (d, s) -> Format.fprintf ppf "%a := copy %a" b d b s
  in
  Format.fprintf ppf "@[<v>";
  Array.iteri
    (fun i (device, n) ->
      Format.fprintf ppf "%a: %d floats on %s@," b i n device)
    d.kinds;
  Format.fprintf ppf "inputs %a, constants %a, kept %a@," buffers
    (List.init d.n_inputs Fun.id)
    buffers
    (List.init d.n_constants (fun i -> d.n_inputs + i))
    buffers d.kept;
  Format.pp_print_list call ppf d.calls;
  Format.fprintf ppf "@]"

(* [interpret inputs constants steps keeps] is the capture whose inputs and
   constants are of [inputs] and [constants] kinds, and whose calls follow
   [steps]: each [(op, a, b, fresh)] reads the [a]th readable buffer, and for an
   addition the [b]th other of its kind, and writes a new buffer if [fresh] or
   if no written buffer fits, else the [b]th that fits. Each [keeps] keeps the
   written buffer of its position. *)
let interpret inputs constants steps keeps =
  let kinds = ref (Array.of_list (inputs @ constants)) in
  let readable = ref (List.init (Array.length !kinds) Fun.id) in
  let written = ref [] in
  let pick l k = List.nth l (k mod List.length l) in
  let kind i = !kinds.(i) in
  let destination k reads fresh b =
    let fits =
      List.filter (fun w -> kind w = k && not (List.mem w reads)) !written
    in
    if fresh || fits = [] then (
      kinds := Array.append !kinds [| k |];
      Array.length !kinds - 1)
    else pick fits b
  in
  let step (op, a, b, fresh) =
    let src = pick !readable a in
    let ((device, n) as k) = kind src in
    let others = List.filter (fun r -> r <> src && kind r = k) !readable in
    let call =
      match (op, others) with
      | 2, _ -> Copy (destination (other device, n) [ src ] fresh b, src)
      | 1, _ :: _ ->
          let s1 = pick others b in
          Add (destination k [ src; s1 ] fresh b, src, s1)
      | _ -> Inc (destination k [ src ] fresh b, src)
    in
    let (Inc (dst, _) | Add (dst, _, _) | Copy (dst, _)) = call in
    if not (List.mem dst !written) then written := !written @ [ dst ];
    if not (List.mem dst !readable) then readable := !readable @ [ dst ];
    call
  in
  let calls = List.map step steps in
  let kept =
    List.filteri
      (fun i _ -> Option.value (List.nth_opt keeps i) ~default:false)
      !written
  in
  {
    kinds = !kinds;
    n_inputs = List.length inputs;
    n_constants = List.length constants;
    calls;
    kept =
      List.sort_uniq compare
        (List.nth !written (List.length !written - 1) :: kept);
  }

let drawn =
  let open Gen in
  let kind = pair (of_list [ "CPU"; "CPU:1" ]) (of_list [ 4; 70 ]) in
  let step =
    let+ op = int_range 0 2 and+ a = nat and+ b = nat and+ fresh = bool in
    (op, a, b, fresh)
  in
  with_pp pp_drawn
    (let+ inputs = list ~size:(int_range 1 3) kind
     and+ constants = list ~size:(int_range 0 2) kind
     and+ steps = list ~size:(int_range 1 8) step
     and+ keeps = list ~size:(int_range 0 8) bool in
     interpret inputs constants steps keeps)

(* The kernels, compiled for the host, of each size. *)

let host = lazy (Run.renderer Rig.host)

let compiled name f =
  let kernel n =
    let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
    let at slot = Ops.index (Shape.placeholder ~slot [ n ] Float32) [ i ] in
    Codegen.to_program
      (Ops.sink
         ~kernel:(Ops.kernel_info ~name:(Printf.sprintf "%s_%d" name n) ())
         [ Ops.end_ (Ops.store (at 0) (f at)) [ i ] ])
      (Lazy.force host)
  in
  lazy (List.map (fun n -> (n, kernel n)) [ 4; 70 ])

let inc =
  compiled "inc" (fun at -> Ops.add (at 1) (Ops.float ~dtype:Float32 1.))

let add = compiled "add" (fun at -> Ops.add (at 1) (at 2))
let devices name = List.assoc name (Run.devices ())

(* The captured schedule of [d], with the buffers it holds and its inputs. *)
let capture_of d =
  let nodes =
    Array.map (fun (device, n) -> Ops.new_buffer device n Float32) d.kinds
  in
  let program kernels dst =
    List.assoc (snd d.kinds.(dst)) (Lazy.force kernels)
  in
  let call = function
    | Inc (dst, s) -> Ops.call (program inc dst) [ nodes.(dst); nodes.(s) ]
    | Add (dst, s0, s1) ->
        Ops.call (program add dst) [ nodes.(dst); nodes.(s0); nodes.(s1) ]
    | Copy (dst, s) -> Kernel_calls.copy_call nodes.(dst) nodes.(s)
  in
  let held =
    List.map (Array.get nodes)
      (List.init d.n_constants (fun i -> d.n_inputs + i) @ d.kept)
  in
  ( Ops.v Op.Linear ~src:(List.map call d.calls),
    held,
    List.init d.n_inputs (Array.get nodes) )

(* An input 4 bytes past a 16-byte boundary: the kernel that adds one to it
   reads it at that phase, and so does its parameter, which a run binds to a
   buffer that starts there. *)

let inc_phased =
  lazy
    (let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
     let out = Shape.placeholder ~slot:0 [ 4 ] Float32
     and src = Shape.param ~shape:[ Ops.Int 4 ] ~phase:4 1 Float32 in
     let at b = Ops.index b [ i ] in
     Codegen.to_program
       (Ops.sink
          ~kernel:(Ops.kernel_info ~name:"inc_phased" ())
          [
            Ops.end_
              (Ops.store (at out)
                 (Ops.add (at src) (Ops.float ~dtype:Float32 1.)))
              [ i ];
          ])
       (Lazy.force host))

(* [values] in a buffer of the host whose first byte lies 4 bytes past a 16-byte
   boundary. *)
let past_boundary values =
  let n = 4 * Array.length values in
  let b = Rig.Buffer.create Rig.host (n + 15) in
  let first = (4 - Rig.Buffer.phase b 16 + 16) mod 16 in
  let v = Rig.Buffer.view b ~first ~length:n in
  Rig.Buffer.copy ~src:(Run.buffer Rig.host Float32 values) ~dst:v;
  v

let runs_a_phased_input () =
  let out = Ops.new_buffer "CPU" 4 Float32
  and input = Ops.new_buffer ~phase:4 "CPU" 4 Float32 in
  let linear =
    Ops.v Op.Linear ~src:[ Ops.call (Lazy.force inc_phased) [ out; input ] ]
  in
  let lowered =
    lowered
      ~targets:(fun n -> Run.target (devices n))
      ~held:[ out ] ~inputs:[ input ] linear
  in
  binds_inputs ~inputs:[ input ] linear lowered;
  let dst = Run.buffer Rig.host Float32 (Array.make 4 (`Float 0.)) in
  let s = Engine.link ~devices ~bound:[ (out, dst) ] lowered in
  let floats xs = Array.map (fun x -> `Float x) xs in
  Engine.run s [| Some (past_boundary (floats [| 1.; 2.; 3.; 4. |])) |];
  equal (array Dtypes.value)
    (floats [| 2.; 3.; 4.; 5. |])
    (Run.values Float32 dst)

(* Scratch at [phase] that a copy writes and a kernel reads at that phase,
   lowered. *)
let scratch_starts () =
  let buf ?phase () = Ops.new_buffer ?phase "CPU" 4 Float32 in
  let out = buf () and src = buf () and scratch = buf ~phase:4 () in
  let linear =
    Ops.v Op.Linear
      ~src:
        [
          Kernel_calls.copy_call scratch src;
          Ops.call (Lazy.force inc_phased) [ out; scratch ];
        ]
  in
  let lowered =
    lowered
      ~targets:(fun n -> Run.target (devices n))
      ~held:[ out; src ] ~inputs:[] linear
  in
  equal
    (list (pair int int))
    [ (16, 4) ]
    (List.sort_uniq compare
       (List.filter_map
          (fun a ->
            match Ops.op (Ops.storage_base a) with
            | Alloc -> Some (Shape.storage_phase a)
            | _ -> None)
          (List.concat_map Ops.src_without_body (Ops.src lowered))))

let phased =
  group "jit_lower › phase"
    [
      test "scratch keeps its phase in an arena" scratch_starts;
      test "an input 4 bytes past 16 bytes runs as a parameter of its phase"
        runs_a_phased_input;
    ]

(* Variables of a capture

   tinygrad's runtime/test_custom_kernel.py::test_scalar_arg_jit and
   test_scalar_arg_jit_fixed_bind: a kernel that takes a variable reads, at each
   run, the value the run binds for a variable of the capture, and keeps the
   binding of any other. *)

let variable name =
  Ops.variable ~dtype:Int32 name (`Int Bigint.zero) (`Int (Bigint.of_int 100))

(* A kernel that adds its variable, in slot 1, to slot 2 into slot 0. *)
let add_variable name = function
  | [ out; v; src ] ->
      let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
      Ops.sink
        ~kernel:(Ops.kernel_info ~name:("add_" ^ name) ())
        [
          Ops.end_
            (Ops.store (Ops.index out [ i ]) (Ops.add (Ops.index src [ i ]) v))
            [ i ];
        ]
  | _ -> invalid_arg "add_variable takes three arguments"

(* [out = (src + m) + n], [m] bound to 10 and [n] to 5, captured. *)
let capture_with_variables () =
  let out = Ops.new_buffer "CPU" 4 Int32
  and mid = Ops.new_buffer "CPU" 4 Int32
  and src = Ops.new_buffer "CPU" 4 Int32 in
  let bound name x = Shape.bind (variable name) (`Int (Bigint.of_int x)) in
  let mid =
    List.hd (Shape.custom_kernel [ mid; bound "m" 10; src ] (add_variable "m"))
  in
  let out =
    List.hd (Shape.custom_kernel [ out; bound "n" 5; mid ] (add_variable "n"))
  in
  let linear, _ =
    Realized.create_linear_with_vars ~cores:Cores.host ~plan:false
      (Ops.sink [ out ])
  in
  (linear, out, src)

let bindings_of name linear =
  List.filter_map
    (fun u ->
      match Ops.arg u with
      | Param { name = Some n; bound; _ } when n = name && Shape.is_variable u
        ->
          Some (Option.map Dtype.Value.to_int bound)
      | _ -> None)
    (Ops.toposort ~calls:Skip linear)

let unbinds_capture_variables () =
  let linear, out, src = capture_with_variables () in
  let lowered =
    lowered
      ~targets:(fun n -> Run.target (devices n))
      ~held:[ Ops.buf_uop out; src ]
      ~inputs:[]
      ~input_vars:[ ("n", 5) ]
      linear
  in
  equal
    (list (option int))
    ~msg:"n, the capture's" [ None ]
    (List.sort_uniq compare (bindings_of "n" lowered));
  equal
    (list (option int))
    ~msg:"m, bound in the function" [ Some 10 ]
    (List.sort_uniq compare (bindings_of "m" lowered));
  let ints xs = Array.map (fun x -> `Int (Bigint.of_int x)) xs in
  let dst = Run.buffer Rig.host Int32 (ints [| 0; 0; 0; 0 |])
  and input = Run.buffer Rig.host Int32 (ints [| 1; 2; 3; 4 |]) in
  let s =
    Engine.link ~devices ~bound:[ (Ops.buf_uop out, dst); (src, input) ] lowered
  in
  List.iter
    (fun n ->
      Engine.run ~vars:[ ("n", n) ] s [||];
      equal
        ~msg:(Printf.sprintf "n = %d" n)
        (array Dtypes.value)
        (ints (Array.map (fun x -> x + 10 + n) [| 1; 2; 3; 4 |]))
        (Run.values Int32 dst))
    [ 1; 5; 7 ]

(* Two custom kernels that add [k] to [src] into [out1] and [out2], one element
   each, [k] bound to [k1] in one and [k2] in the other: the schedule runs them
   as one kernel. A name of one value is a variable of the capture, which each
   run binds; a name of two is none, and each keeps its binding. *)
let merged_custom_kernels (k1, k2) () =
  let one () = Ops.new_buffer "CPU" 1 Int32 in
  let out1 = one () and out2 = one () and src = one () in
  let add = function
    | [ out; v; src ] ->
        let at b = Ops.index b [ Ops.int 0 ] in
        Ops.sink ~kernel:(Ops.kernel_info ())
          [ Ops.store (at out) Ops.O.(at src + v) ]
    | _ -> invalid_arg "add takes three arguments"
  in
  let custom out x =
    let bound = Shape.bind (variable "k") (`Int (Bigint.of_int x)) in
    List.hd (Shape.custom_kernel [ out; bound; src ] add)
  in
  let linear, vars =
    Realized.create_linear_with_vars ~cores:Cores.host ~plan:false
      (Ops.sink [ custom out1 k1; custom out2 k2 ])
  in
  equal int ~msg:"kernels" 1 (List.length (Ops.src linear));
  let lowered =
    lowered
      ~targets:(fun n -> Run.target (devices n))
      ~held:[ out1; out2; src ] ~inputs:[] ~input_vars:vars linear
  in
  let ints xs = Array.map (fun x -> `Int (Bigint.of_int x)) xs in
  let dst1 = Run.buffer Rig.host Int32 (ints [| 0 |])
  and dst2 = Run.buffer Rig.host Int32 (ints [| 0 |])
  and input = Run.buffer Rig.host Int32 (ints [| 10 |]) in
  let s =
    Engine.link ~devices
      ~bound:[ (out1, dst1); (out2, dst2); (src, input) ]
      lowered
  in
  List.iter
    (fun n ->
      let k1, k2 = if k1 = k2 then (n, n) else (k1, k2) in
      Engine.run ~vars:(List.map (fun (name, _) -> (name, n)) vars) s [||];
      let msg = Printf.sprintf "k = %d" n in
      equal ~msg (array Dtypes.value)
        (ints [| 10 + k1 |])
        (Run.values Int32 dst1);
      equal ~msg (array Dtypes.value)
        (ints [| 10 + k2 |])
        (Run.values Int32 dst2))
    [ 1; 5; 7 ]

(* The intermediate [mid] of a capture is a view of an arena of bytes. *)
let storage_of_lowered () =
  let linear, out, src = capture_with_variables () in
  let lowered =
    lowered
      ~targets:(fun n -> Run.target (devices n))
      ~held:[ Ops.buf_uop out; src ]
      ~inputs:[] linear
  in
  List.filter_map
    (fun u ->
      if Ops.op u = Op.Alloc then Some (Shape.max_numel u, Ops.dtype u)
      else None)
    (Ops.toposort ~calls:Skip lowered)

(* The arenas of a capture lowered on CPU:1: [copied], a copy of the input,
   lives from the copy to the first kernel, and [k1] and [k2], which only
   kernels take, from the kernel that writes each to the one that reads it. *)
let arenas_lowered () =
  let node d = Ops.new_buffer d 4 Float32 in
  let input = node "CPU" and copied = node "CPU:1" in
  let k1 = node "CPU:1" and k2 = node "CPU:1" and out = node "CPU:1" in
  let inc = List.assoc 4 (Lazy.force inc) in
  let linear =
    Ops.v Op.Linear
      ~src:
        [
          Kernel_calls.copy_call copied input;
          Ops.call inc [ k1; copied ];
          Ops.call inc [ k2; k1 ];
          Ops.call inc [ out; k2 ];
        ]
  in
  let lowered =
    lowered
      ~targets:(fun n -> Run.target (devices n))
      ~held:[ input; out ] ~inputs:[] linear
  in
  List.filter_map
    (fun u -> if Ops.op u = Op.Alloc then Some (Shape.max_numel u) else None)
    (Ops.toposort ~calls:Skip lowered)

let arenas =
  group "jit_lower › arenas"
    [
      test "a buffer not held is a view of an arena of bytes" (fun () ->
          equal
            (list (pair int Dtypes.dtype))
            [ (256, Dtype.Int8) ]
            (storage_of_lowered ()));
      test "a device's buffers share one arena, a copy's among them" (fun () ->
          equal (list int) [ 512 ] (arenas_lowered ()));
    ]

let captured_variables =
  group "jit_lower › variables"
    [
      test
        "a run binds each variable of the capture, and any other keeps its \
         binding"
        unbinds_capture_variables;
      test "merged custom kernels of one value read each run's"
        (merged_custom_kernels (3, 3));
      test "merged custom kernels of two values keep each its own"
        (merged_custom_kernels (3, 5));
    ]

let lower_drawn (linear, held, inputs) =
  lowered ~targets:(fun n -> Run.target (devices n)) ~held ~inputs linear

let replays_drawn d =
  let ((linear, held, inputs) as c) = capture_of d in
  let lowered = lower_drawn c in
  let arenas = plans_around ~held ~inputs linear lowered in
  let planned =
    List.filter
      (fun b -> not (List.memq b held || List.memq b inputs))
      (storage linear)
  in
  cover "an arena holds several buffers"
    (List.length arenas < List.length planned);
  cover "a copy" (List.exists (function Copy _ -> true | _ -> false) d.calls);
  let runs = [ (0, []); (5, []) ] in
  equal contents
    (unplanned ~devices ~held ~inputs linear runs)
    (replayed ~devices ~held ~inputs linear lowered runs)

let drawn_laws =
  group "jit_lower"
    [
      prop "a lowering replays what a drawn capture leaves, run unplanned" drawn
        replays_drawn;
      prop "places no held buffer or input of a drawn capture in an arena" drawn
        (fun d ->
          let ((linear, held, inputs) as c) = capture_of d in
          ignore (plans_around ~held ~inputs linear (lower_drawn c)));
      prop "makes each input of a drawn capture the parameter of its slot" drawn
        (fun d ->
          let ((linear, _, inputs) as c) = capture_of d in
          binds_inputs ~inputs linear (lower_drawn c));
      prop "lowers one drawn capture over other buffers to one schedule" drawn
        (fun d ->
          lowers_the_same (fun () ->
              let linear, held, inputs = capture_of d in
              Jit.jit_lower
                ~targets:(fun n -> Run.target (devices n))
                (replayable ~held ~inputs linear)));
    ]

let () =
  exit
    (run "Jit"
       [
         captures;
         recorded;
         replays;
         phased;
         captured_variables;
         arenas;
         drawn_laws;
       ])
