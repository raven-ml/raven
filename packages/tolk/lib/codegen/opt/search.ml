(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape
module K = Postrange.Scheduler

let setting = Setting.value
let debug () = setting Setting.debug
let upto n = List.init n Fun.id

(* Actions *)

(* The level of the search's tensor cores: [2] admits every kernel that [0] and
   [1] admit, and more, and the search measures what it admits. *)
let tc_opt_all = 2

let actions () =
  let split ?(top = false) target amounts axes =
    List.concat_map
      (fun amount ->
        List.map (fun axis -> Opt.Split { axis; amount; target; top }) axes)
      amounts
  in
  let use_tc = setting Setting.use_tc in
  let tc tc_opt axis = Opt.Tc { axis; tc_select = -1; tc_opt; use_tc } in
  List.concat
    [
      split Upcast [ 0; 2; 3; 4; 5; 7 ] (upto 10);
      split Local [ 0; 2; 3; 4; 8; 13; 16; 29 ] (upto 8);
      split ~top:true Local [ 13; 16; 28; 29; 32; 49; 64; 256 ] (upto 8);
      (if setting Setting.beam_padto then
         List.map (fun axis -> Opt.Padto { axis; amount = 32 }) (upto 7)
       else []);
      split Local [ 32 ] [ 0 ];
      [ tc 0 0 ];
      (* covers resnet kernels (3 global * 3 reduce) *)
      List.map (tc tc_opt_all) (upto 9);
      List.concat_map
        (fun axis ->
          List.map
            (fun with_axis -> Opt.Swap { axis; with_axis })
            (List.init (4 - axis) (fun i -> axis + 1 + i)))
        (upto 5);
    ]

(* Timing *)

(* The workgroups a program is timed on at most, with [allow_test_size]. *)
let max_global_size = 65536

(* The runs of a timing, at most, and the factor of the beam's first kernel's
   time past which a candidate's timing stops. *)
let runs_per_timing = 3
let early_stop_factor = 3.

(* Products in integers of any size, as Python's: the sizes of a launch, and the
   lanes and threads of a kernel, can multiply past an int. *)
let zprod l = List.fold_left (fun z n -> Bigint.(z * of_int n)) Bigint.one l

let get_test_global_size input =
  let rec halve_last_above_16 = function
    | [] -> []
    | n :: rest when n > 16 -> (n / 2) :: rest
    | n :: rest -> n :: halve_last_above_16 rest
  in
  let rec shrink size =
    if Bigint.leq (zprod size) (Bigint.of_int max_global_size) then size
    else shrink (List.rev (halve_last_above_16 (List.rev size)))
  in
  let size = shrink input in
  (size, Bigint.to_float (zprod input) /. Bigint.to_float (zprod size))

(* The program timed for [prg]: with [allow_test_size], one launching fewer
   workgroups, and the factor that scales its times up. A host program that runs
   its loop in blocks counts the loop's iterations as its global size, and its
   launch runs them all whatever that size: it launches no workgroups. *)
let test_size ~allow_test_size ~value prg =
  let split =
    match arg (nth prg 0) with Kernel k -> Option.is_some k.split | _ -> false
  in
  match arg prg with
  | Program _ when split -> (prg, 1.)
  | Program info ->
      let infer s = sym_compile s (fun v () -> value v) () in
      let size = List.map infer info.global_size in
      let global_size, factor =
        if allow_test_size then get_test_global_size size else (size, 1.)
      in
      let global_size = List.map (fun n -> Int n) global_size in
      let local_size = List.map (fun s -> Int (infer s)) info.local_size in
      (replace prg ~arg:(Program { info with global_size; local_size }), factor)
  | _ -> invalid_arg "a candidate without its program"

(* A candidate is timed through its call: storage keeps its slots, named by the
   target's [device], which [link] places on a device of the target, and each
   variable is passed itself, which [time] binds. [positionals] holds the
   kernel's positional scalars in their slots, each passed its sample, whether
   or not the program reads it as a parameter: a launch may read it alone, as a
   host program in blocks counts its iterations. An unused slot holds 0. *)
let timed_call ~device ~positionals prg =
  let passed u =
    match arg u with
    | Param p when op u = Op.Param && p.addrspace <> Dtype.Alu ->
        Some (p.slot, replace u ~arg:(Param { p with device = Some device }))
    | Param { name = Some _; slot; _ } when op u = Op.Param -> Some (slot, u)
    | _ -> None
  in
  let arguments = positionals @ List.filter_map passed (kernel_params prg) in
  let n = List.fold_left (fun n (slot, _) -> max n (slot + 1)) 0 arguments in
  let argument slot =
    match List.assoc_opt slot arguments with
    | Some u -> u
    | None -> const ~dtype:Dtype.Int32 (`Int Bigint.zero)
  in
  call prg (List.init n argument)

(* The least time of [linked], run up to [runs_per_timing] times, stopping once
   it exceeds [early_stop]. *)
let time_program ~time ~early_stop ~factor ~vars linked =
  let rec go tm n =
    let tm = Float.min tm (time ~vars linked *. factor) in
    if n = 1 || early_stop < tm then tm else go tm (n - 1)
  in
  go infinity runs_per_timing

(* The least times of [a] and [b], each a linked program and the factor that
   scales its times up, run [runs_per_timing] times each in turn, [a] first, so
   that both run at the clocks of one moment. A run whose time raises [Failure]
   is infinite. *)
let time_pair ~time ~vars (a, fa) (b, fb) =
  let run linked factor =
    match time ~vars linked with
    | t -> t *. factor
    | exception Failure _ -> infinity
  in
  let rec go n ta tb =
    if n = 0 then (ta, tb)
    else
      let ta = Float.min ta (run a fa) in
      let tb = Float.min tb (run b fb) in
      go (n - 1) ta tb
  in
  go runs_per_timing infinity infinity

(* Compiling *)

(* The seconds since [start], a reading of the host's monotonic clock. *)
let since start = Float.of_int (Rig_clock.now () - start) *. 1e-9

(* A kernel linearized, dropped past the cap, then compiled for [ren]: its
   program and compile time. *)
let try_compile (ren : Renderer.t) k =
  let st = Rig_clock.now () in
  match
    let ast = K.get_optimized_ast ~name_override:"test" k in
    let lin = Codegen.linearize ~optimize:true ast ren in
    let uops = List.length (src (nth lin 1)) in
    let uops_max = setting Setting.beam_uops_max in
    if uops_max > 0 && uops >= uops_max then (
      if setting Setting.beam_log_surpass_max then
        Printf.printf "too many uops. len(uops)=%d, uops_max=%d\n%!" uops
          uops_max;
      None)
    else
      (* Bound before the clock is read: a tuple's components are evaluated
         right to left. *)
      let prg = Codegen.compile lin ren in
      Some (prg, since st)
  with
  | compiled -> compiled
  | exception (Sys.Break as e) -> raise e
  | exception (Failure _ as e) ->
      if debug () >= 4 then print_endline (Printexc.to_string e);
      None
  | exception e when setting Setting.beam_strict_mode -> raise e
  | exception _ -> None

(* Candidates *)

(* The least and greatest product of [sizes] over their variables' values. *)
let product_bounds sizes =
  let bound f = function
    | Int n -> Bigint.of_int n
    | Sym u -> (
        match f u with `Int z -> z | _ -> invalid_arg "a size is no integer")
  in
  List.fold_left
    (fun (lo, hi) s -> Bigint.(lo * bound vmin s, hi * bound vmax s))
    (Bigint.one, Bigint.one) sizes

(* Whether a product of bounds [(lo, hi)] exceeds [limit], which its variables'
   values must decide. *)
let exceeds (lo, hi) limit =
  if Bigint.gt lo (Bigint.of_int limit) then true
  else if Bigint.leq hi (Bigint.of_int limit) then false
  else invalid_arg "the lanes or threads of a candidate depend on a variable"

let too_many ~max_up ~max_lcl k =
  let shape = K.full_shape k in
  let size types =
    product_bounds (List.map (List.nth shape) (K.axes_of k types))
  in
  let tc_up =
    let tc u =
      match arg u with
      | Wmma { dims = n, m, depth; threads; _ } -> Some (n * m * depth / threads)
      | _ -> None
    in
    Option.value ~default:1
      (List.find_map tc (Nodes.to_list (backward_slice ~calls:Skip (K.ast k))))
  in
  let up =
    let lo, hi = size [ Upcast ] in
    Bigint.(floordiv lo (of_int tc_up), floordiv hi (of_int tc_up))
  and lcl = size [ Warp; Local ] in
  let too_many = exceeds up max_up || exceeds lcl max_lcl in
  if too_many && setting Setting.beam_log_surpass_max then
    Printf.printf
      "too many upcast/local. up//tc_up=%s, max_up=%d, lcl=%s, max_lcl=%d\n%!"
      (Bigint.to_string (snd up))
      max_up
      (Bigint.to_string (snd lcl))
      max_lcl;
  too_many

let redundant actions k = function
  | Opt.Tc _ -> false
  | a when Opt.axis a >= K.shape_len k -> true
  | Opt.Split s ->
      Sint.equal (List.nth (K.full_shape k) s.axis) (Int s.amount)
      && List.exists (Opt.equal (Opt.Split { s with amount = 0 })) actions
  | _ -> false

let get_kernel_actions ?max_up k =
  let max_up = Option.value max_up ~default:(setting Setting.beam_upcast_max) in
  let max_lcl = setting Setting.beam_local_max and actions = actions () in
  let act a =
    if redundant actions k a then None
    else
      let k' = K.copy k in
      match K.apply_opt k' a with
      | Ok _ when not (too_many ~max_up ~max_lcl k') -> Some (a, k')
      | _ -> None
  in
  List.filter_map act actions

(* Samples *)

type samples = Codegen.samples = {
  args : (int * int) list;
  vars : (string * int) list;
}

(* The sample of the scalar [v] of a kernel, found by its name, or by its slot
   within this kernel, as [Compile.call_samples] keys it: lowering may change a
   parameter's dtype. *)
let sample samples v =
  let found =
    match param_arg_of v with
    | { name = Some name; _ } -> List.assoc_opt name samples.vars
    | { slot; _ } -> List.assoc_opt slot samples.args
  in
  match found with
  | Some x -> x
  | None -> invalid_arg (Format.asprintf "the scalar %a has no sample" pp v)

(* The named variables of [ast] at their samples. Raises [Invalid_argument] if a
   scalar of [ast] has none. *)
let named samples ast =
  List.filter_map
    (fun v ->
      let x = sample samples v in
      Option.map (fun n -> (n, x)) (param_arg_of v).name)
    (variables ast)

(* A constant of each positional scalar of [ast] at its sample, by its slot. *)
let positionals samples ast =
  let positional v =
    match arg v with
    | Param { name = None; slot; _ } when op v = Op.Param ->
        let sample = `Int (Bigint.of_int (sample samples v)) in
        Some (slot, const ~dtype:(dtype v) sample)
    | _ -> None
  in
  List.filter_map positional (variables ast)

(* The operations [prg]'s kernel estimates at the samples, [0] if unknown. *)
let compute_ops samples prg =
  match arg (nth prg 0) with
  | Kernel { estimates = Some e; _ } ->
      Bigint.to_float (sym_compile_z e.ops (fun v () -> sample samples v) ())
  | _ -> 0.

(* The cache *)

(* The cache keeps each optimisation as five integers: its kind, axis and
   arguments. *)
let opt_ints = function
  | Opt.Tc t -> [ 0; t.axis; t.tc_select; t.tc_opt; t.use_tc ]
  | Split s ->
      let target =
        match s.target with Upcast -> 0 | Global -> 1 | Local -> 2
      in
      [ 1; s.axis; s.amount; target; Bool.to_int s.top ]
  | Padto p -> [ 2; p.axis; p.amount; 0; 0 ]
  | Swap s -> [ 3; s.axis; s.with_axis; 0; 0 ]

let encode_opts opts =
  String.concat " " (List.map string_of_int (List.concat_map opt_ints opts))

let decode_opts s =
  let malformed () =
    failwith ("malformed optimisations in the beam cache: " ^ s)
  in
  let int w =
    match int_of_string_opt w with Some n -> n | None -> malformed ()
  in
  let rec opts = function
    | [] -> []
    | 0 :: axis :: tc_select :: tc_opt :: use_tc :: rest ->
        Opt.Tc { axis; tc_select; tc_opt; use_tc } :: opts rest
    | 1 :: axis :: amount :: ((0 | 1 | 2) as target) :: top :: rest ->
        let target =
          match target with 0 -> Opt.Upcast | 1 -> Global | _ -> Local
        in
        Opt.Split { axis; amount; target; top = top <> 0 } :: opts rest
    | 2 :: axis :: amount :: _ :: _ :: rest ->
        Opt.Padto { axis; amount } :: opts rest
    | 3 :: axis :: with_axis :: _ :: _ :: rest ->
        Opt.Swap { axis; with_axis } :: opts rest
    | _ -> malformed ()
  in
  if s = "" then [] else opts (List.map int (String.split_on_char ' ' s))

(* What a search's result is a function of, but the times it measures: the
   kernel, the search, the renderer, its compiler, the part it times on, what
   shapes compilation, among which the settings that pick the candidates, and
   this library's sources. *)
let cache_key ~part ~allow_test_size amt s =
  let ren = K.ren s in
  String.concat "\x00"
    ([
       Source_digest.digest;
       key (K.ast s);
       string_of_int amt;
       string_of_bool allow_test_size;
       ren.name;
       Helpers.Target.key ren.target;
       Option.value (Renderer.Compiler.cachekey ren.compiler) ~default:"";
       part;
     ]
    @ List.map (fun (k, v) -> k ^ "=" ^ v) (Setting.shaping ()))

(* The optimisations kept under [key]. A damaged entry is searched again, as one
   never kept. *)
let kept key =
  if setting Setting.ignore_beam_cache then None
  else
    try Helpers.Diskcache.get ~table:"beam_search" key
    with Failure _ | Sys_error _ -> None

(* A copy of [s] with the optimisations [opts] holds beyond those [s] has. *)
let reapplied s opts =
  let k = K.copy s in
  let applied = List.length (K.applied_opts s) in
  let apply o =
    match K.apply_opt k o with
    | Ok _ -> ()
    | Error why -> failwith (Lazy.force why)
  in
  List.iter apply (List.drop applied (decode_opts opts));
  k

(* Rounds *)

(* A candidate whose estimated operations exceed this many times the fewest of
   its round so far is not timed. *)
let compute_ratio = 1000.

let pp_opts =
  Format.(pp_print_list ~pp_sep:(fun ppf () -> pp_print_string ppf ", ") Opt.pp)

let binary prg =
  match arg (nth prg 3) with
  | Bytes lib -> lib
  | _ -> invalid_arg "a program without its binary"

(* A round's decision from the times of the beam's first and the round's
   fastest. [inf -. inf] is NaN, so two infinite times stop the search. *)
type verdict = Go_on | Stop | Stop_at_fastest

let verdict ~min_progress ~first ~fastest =
  if fastest >= min_progress && first -. fastest >= min_progress then Go_on
  else if fastest < first then Stop_at_fastest
  else Stop

let beam_search ~part ~link ~time ~samples ?allow_test_size amt s =
  if amt < 1 then
    invalid_arg
      (Printf.sprintf "a beam search needs a positive width, not %d" amt);
  (* Read before the cache, so that a scalar without a sample raises. *)
  let vars = named samples (K.ast s) in
  let allow_test_size =
    Option.value allow_test_size ~default:(setting Setting.beam_estimate)
  in
  let key = cache_key ~part ~allow_test_size amt s in
  match kept key with
  | Some opts -> reapplied s opts
  | None ->
      let beam_debug = setting Setting.beam_debug in
      let positionals = positionals samples (K.ast s) in
      let min_progress = setting Setting.beam_min_progress /. 1e6 in
      let seen_libs = Hashtbl.create 256 in
      (* Candidates compile through the compiler's disk cache. *)
      let ren =
        let ren = K.ren s in
        Renderer.with_compiler
          (Renderer.Compiler.v
             ~disassemble:(Renderer.Compiler.disassemble ren.compiler)
             (Renderer.Compiler.compile_cached ren.compiler))
          ren
      in
      let device = ren.target.device in
      (* [f i k] applied to each kernel [k] of [ks], the [i]th, and its
         compilation, in the order the compilations end, while other domains
         compile the rest. *)
      let compile ks f =
        Worker.iter
          (fun (_, k) -> try_compile ren k)
          (fun (i, k) r -> f i k r)
          (List.mapi (fun i k -> (i, k)) ks)
      in
      (* [k]'s program linked, with the factor that scales its times up, and its
         time with an early stop, or [None] if its linking or timing failed. *)
      let timing k prg ~early_stop =
        match
          let prg, factor =
            test_size ~allow_test_size ~value:(sample samples) prg
          in
          let linked = link (timed_call ~device ~positionals prg) in
          ((linked, factor), time_program ~time ~vars ~early_stop ~factor linked)
        with
        | r -> Some r
        | exception e -> (
            let bt = Printexc.get_raw_backtrace () in
            if beam_debug > 0 then
              Format.printf "BEAM failed for opts: [%a]@.%s@." pp_opts
                (K.applied_opts k) (Printexc.to_string e);
            match e with
            | Failure _ -> None
            | e -> Printexc.raise_with_backtrace e bt)
      in
      let st = Rig_clock.now () in
      let elapsed () = since st in
      if beam_debug > 0 then
        Format.printf "BEAM_SEARCH:@.%s@."
          (Uir.render (replace (K.ast s) ~arg:No_arg));
      if debug () >= 2 then
        Printf.printf "   0.00s:                from   1 ->   1 actions %s\n%!"
          (K.colored_shape s);
      (* [first] is the beam's first kernel's linked program and factor, [None]
         while the beam is [s], untimed. *)
      let rec search beam first =
        let best = snd (List.hd beam) in
        let candidates =
          List.concat_map
            (fun (k, _) -> List.map snd (get_kernel_actions k))
            beam
        in
        let n = List.length candidates in
        let timed = ref [] and least_compute_ops = ref infinity in
        (* The fastest candidate so far, as [opts] orders them: its kernel, its
           time and its linked program, the only one kept past its timing. *)
        let fastest = ref None in
        let print_timed i cand prg compile_et tm =
          let verbose = beam_debug > 1 in
          if verbose || debug () >= 2 then
            let tm = Helpers.time_to_str ~w:12 tm in
            let progress = List.length !timed in
            if verbose then
              Printf.printf
                "%7.2fs: %5d %5d uops %s compile/%s run       %4d/%4d         %s\n\
                 %!"
                (elapsed ()) i
                (List.length (src (nth prg 1)))
                (Helpers.time_to_str ~w:12 compile_et)
                tm progress n (K.colored_shape cand)
            else
              Printf.printf "\r%7.2fs: %s       %4d/%4d         %s\027[K%!"
                (elapsed ()) tm progress n (K.colored_shape cand)
        in
        (* Whether [prg]'s estimated operations exceed [compute_ratio] times the
           fewest of this round's programs so far, its own counted. *)
        let too_costly prg =
          let ops = compute_ops samples prg in
          least_compute_ops := Float.min ops !least_compute_ops;
          let costly = !least_compute_ops *. compute_ratio < ops in
          if costly && setting Setting.beam_log_surpass_max then
            Printf.printf "too much compute. %g when least is %g\n%!" ops
              !least_compute_ops;
          costly
        in
        let time_candidate i cand prg lib compile_et =
          Hashtbl.add seen_libs lib ();
          match timing cand prg ~early_stop:(best *. early_stop_factor) with
          | None -> ()
          | Some (linked, tm) ->
              timed := (cand, tm) :: !timed;
              (match !fastest with
              | Some (_, t, _) when Float.compare t tm <= 0 -> ()
              | _ -> fastest := Some (cand, tm, linked));
              print_timed i cand prg compile_et tm
        in
        (* A binary timed before is dropped before its cost is counted. *)
        let consider i cand = function
          | None -> ()
          | Some (prg, compile_et) ->
              let lib = binary prg in
              if not (Hashtbl.mem seen_libs lib || too_costly prg) then
                time_candidate i cand prg lib compile_et
        in
        compile candidates consider;
        let opts =
          List.stable_sort
            (fun (_, t0) (_, t1) -> Float.compare t0 t1)
            (List.rev !timed)
        in
        let report ~exiting beam =
          if debug () >= 2 then
            let tm = Helpers.time_to_str ~w:12 (snd (List.hd beam)) in
            Printf.printf "\r%7.2fs: %s from %3d -> %3d actions\027[K %s\n%!"
              (elapsed ())
              (if exiting then Helpers.colored Green tm else tm)
              n (List.length opts)
              (K.colored_shape (fst (List.hd beam)))
        in
        let stop beam =
          report ~exiting:true beam;
          beam
        in
        match !fastest with
        | None -> stop beam
        | Some (k, tm, linked) -> (
            (* The beam's first and the fastest, timed again in turn: a clock
               that moved since the beam's first was timed, rounds ago, moves
               both. *)
            let first_tm, fastest_tm =
              match first with
              | None -> (infinity, tm)
              | Some first ->
                  let again = time_pair ~time ~vars first linked in
                  if beam_debug > 0 then
                    Printf.printf
                      "BEAM_SEARCH: the beam's first %s, %s before, against \
                       the fastest %s, %s before\n\
                       %!"
                      (Helpers.time_to_str ~w:0 (fst again))
                      (Helpers.time_to_str ~w:0 best)
                      (Helpers.time_to_str ~w:0 (snd again))
                      (Helpers.time_to_str ~w:0 tm);
                  again
            in
            match verdict ~min_progress ~first:first_tm ~fastest:fastest_tm with
            | Go_on ->
                let beam = List.take amt opts in
                report ~exiting:false beam;
                search beam (Some linked)
            | Stop_at_fastest -> stop [ (k, tm) ]
            | Stop -> stop beam)
      in
      (* [s] starts the beam, untimed, of an infinite time. *)
      let k, tm = List.hd (search [ (s, infinity) ] None) in
      Helpers.Diskcache.put ~table:"beam_search" key
        (encode_opts (K.applied_opts k));
      if beam_debug > 0 then
        Format.printf "BEAM_SEARCH: final tm=%s, applied_opts=[%a]@."
          (Helpers.time_to_str ~w:0 tm)
          pp_opts (K.applied_opts k);
      k
