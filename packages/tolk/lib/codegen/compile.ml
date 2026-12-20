(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Kernels to compile *)

(* [computable d r ast] raises {!Device.Uncomputable} where a node of the kernel
   [ast], a launch's members and the functions it calls included, has a data
   type that the kernels of [r], the renderer for [d], neither have nor emulate
   ({!Decomp_dtype.computes}): float64 on Metal, whose compiler rejects the
   [double] the renderer would write. *)
let computable d r ast =
  let has = Decomp_dtype.computes r in
  let lacks u =
    let dt = dtype u in
    Dtype.mem dt Dtype.all && not (Dtype.mem dt has)
  in
  match List.find_opt lacks (toposort ~calls:Enter ast) with
  | None -> ()
  | Some u ->
      let dt = Dtype.name (dtype u) in
      let reason =
        Printf.sprintf "a kernel of %s values on %s, whose kernels have no %s"
          dt d dt
      in
      raise (Device.Uncomputable { device = d; reason })

(* The kernel that the call [c] calls and the renderer of its device, if it
   calls one to compile. *)
let get_call_to_compile targets c =
  let ast = body c in
  match (op ast, arg ast) with
  | Op.Sink, Kernel _ ->
      (* A kernel's parameters name no device: it runs on its call's first
         storage argument's, as the engine launches it. *)
      let first = List.nth_opt (Hcq2.get_call_arg_uops c) 0 in
      let d =
        match Option.bind first device with
        | Some d -> d
        | None -> invalid_arg "a kernel's first storage needs a device"
      in
      let renderer = Device.renderer (targets d) in
      let r = Result.fold ~ok:Fun.id ~error:invalid_arg renderer in
      computable d r ast;
      Some (ast, r)
  | _ -> None

let calls linear =
  List.filter (fun u -> op u = Op.Call) (toposort ~calls:Skip linear)

(* Those of [calls] that call a kernel to compile, each with the kernel and its
   renderer. *)
let to_compile targets calls =
  let found c = Option.map (fun k -> (c, k)) (get_call_to_compile targets c) in
  List.filter_map found calls

(* Whether the call [c] on a target of [r]'s calls a launch that stays whole, as
   the target's programs hold one kernel: each member becomes a program. *)
let stays_whole (r : Renderer.t) c =
  r.launch_members = 1 && Shape.is_launch (body c)

(* The calls whose kernels [c]'s programs are of: the members of a launch that
   {!stays_whole}, or [c]. *)
let program_calls targets c =
  match get_call_to_compile targets c with
  | Some (_, r) when stays_whole r c -> Shape.launch_members c
  | Some _ | None -> [ c ]

(* Collecting kernels *)

type kernel = {
  name : string;
  key : string;
  ast : Ops.t;
  renderer : Renderer.t;
  opts : Opt.t list;
}

(* The kernels [lower_and_compile] finds on a domain while a [kernels] runs
   there, latest first. *)
let found : kernel list ref option Domain.DLS.key =
  Domain.DLS.new_key (fun () -> None)

let collecting () = Option.is_some (Domain.DLS.get found)

let kernels f =
  let outer = Domain.DLS.get found and inner = ref [] in
  Domain.DLS.set found (Some inner);
  let v = Fun.protect ~finally:(fun () -> Domain.DLS.set found outer) f in
  (v, List.rev !inner)

(* Records [prg]'s kernel where a [kernels] collects on this domain. *)
let note prg key ast renderer =
  match (Domain.DLS.get found, arg (nth prg 0)) with
  | Some l, Kernel k ->
      l := { name = k.name; key; ast; renderer; opts = k.applied_opts } :: !l
  | _ -> ()

(* What a target can run

   Any subset of a launch is a launch, so one that its target can't run splits
   into its members' classes, and each class by what one program of the target
   holds. A member placed wrongly is refused when its launch is lowered
   ({!Uniform.check}). *)

(* Whether the kernel [b] fixes its threads, or reduces, for which it may make
   them share values. *)
let holds_threads b =
  Postrange.threads_fixed b
  || List.exists (fun u -> op u = Op.Reduce) (toposort ~calls:Enter b)

(* The kernel a launch lowers the member [m] from
   ({!Codegen.program_kernel}). *)
let member_kernel m = Codegen.program_kernel (body m)

(* The kernels the members [ms] call, each once. A launch lowers members of one
   kernel and as many arguments as one body. *)
let bodies ms =
  List.fold_left
    (fun acc m ->
      let b = member_kernel m and n = List.length (src_without_body m) in
      if List.exists (fun (b', n') -> b' == b && n' = n) acc then acc
      else (b, n) :: acc)
    [] ms

(* The members [ms], in order, as launches that one program of [ren] holds, the
   body of a kernel [b] declaring [memory b] bytes of shared memory. *)
let fitted ~memory (ren : Renderer.t) ms =
  let limit = Setting.value Setting.max_kernel_buffers in
  let fits ms =
    let args = dedup_nodes (List.concat_map src_without_body ms) in
    let buffers = List.filter (fun a -> addrspace a <> Some Dtype.Alu) args in
    List.compare_length_with ms ren.launch_members <= 0
    && List.compare_length_with args ren.launch_args <= 0
    && (limit = 0 || List.compare_length_with buffers limit <= 0)
    && List.fold_left (fun n (b, _) -> n + memory b) 0 (bodies ms)
       <= ren.shared_max
  in
  let add launches m =
    match launches with
    | ms :: rest when fits (m :: ms) -> (m :: ms) :: rest
    | _ -> [ m ] :: launches
  in
  let launch = function [ m ] -> m | ms -> Shape.launch (List.rev ms) in
  List.rev_map launch (List.fold_left add [] ms)

(* The class of a member, whose members alone share a launch: [Free] holds no
   threads, [Threads n] holds [n], and [Searched b] the threads that a search of
   the kernel [b] will find. *)
type class_key = Free | Threads of int | Searched of Ops.t

let same_class c c' =
  match (c, c') with
  | Free, Free -> true
  | Threads n, Threads n' -> n = n'
  | Searched b, Searched b' -> b == b'
  | (Free | Threads _ | Searched _), _ -> false

(* Whether the kernel [b] asks for a beam search, whose threads are known only
   once it is searched. *)
let searched b = match arg b with Kernel k -> k.beam > 0 | _ -> false

(* The kernels whose threads and memory the split of the launch [e] for [ren]
   reads: where its members that hold threads and ask for no search call
   several. Members of one kernel have its threads, and their body's memory is
   what the kernel declares alone. *)
let read_kernels (ren : Renderer.t) e =
  let counted =
    List.filter
      (fun m ->
        let b = body m in
        holds_threads b && not (ren.has_local && searched b))
      (Shape.launch_members e)
  in
  let kernels = List.sort_uniq Ops.compare (List.map member_kernel counted) in
  if
    ren.has_local && ren.launch_locals && List.compare_length_with kernels 1 > 0
  then kernels
  else []

(* [e], a launch of the renderer [ren]'s target, as launches it can run, with
   [read] holding the threads and memory of [e]'s {!read_kernels}. Where the
   target can't declare shared memory in a launch, the members that hold threads
   run alone, first. On a target without workgroups no kernel is read, and the
   members that hold threads join one class. *)
let split_read ~read (ren : Renderer.t) e =
  let workgroup b = Option.value (List.assq_opt b read) ~default:(0, 0) in
  let threads b = fst (workgroup b) and memory b = snd (workgroup b) in
  let class_of m =
    let b = member_kernel m in
    if not (holds_threads (body m)) then Free
    else if ren.has_local && searched b then Searched b
    else Threads (threads b)
  in
  (* Classes in the order of their first members, which are last first. *)
  let rec add c m = function
    | (c', ms) :: rest when same_class c c' -> (c', m :: ms) :: rest
    | other :: rest -> other :: add c m rest
    | [] -> [ (c, [ m ]) ]
  in
  let runs_alone m = (not ren.launch_locals) && holds_threads (body m) in
  let alone, shared = List.partition runs_alone (Shape.launch_members e) in
  let classes =
    List.fold_left (fun classes m -> add (class_of m) m classes) [] shared
  in
  alone
  @ List.concat_map (fun (_, ms) -> fitted ~memory ren (List.rev ms)) classes

let split_launch ?lowered ren e =
  if stays_whole ren e then [ e ]
  else
    let kernels = read_kernels ren e in
    let read =
      Codegen.workgroups ?lowered (List.map (fun b -> (b, ren)) kernels)
    in
    split_read ~read:(List.combine kernels read) ren e

(* [linear] with each launch as launches its target can run, in loops too. The
   kernels whose threads the splits read are read first, on several domains
   ({!Codegen.workgroups}), as programs are made: from no cache each is lowered
   there, in place of the program that then takes its lowering. *)
let split_launches ?lowered targets linear =
  let launches =
    List.filter (fun c -> Shape.is_launch (body c)) (calls linear)
    |> to_compile targets
    |> List.filter (fun (c, (_, ren)) -> not (stays_whole ren c))
  in
  let same (b, ren) (b', ren') = b == b' && ren == ren' in
  let add reads read =
    if List.exists (same read) reads then reads else read :: reads
  in
  let reads_of (c, (_, ren)) =
    List.map (fun b -> (b, ren)) (read_kernels ren c)
  in
  let reads =
    List.rev (List.fold_left add [] (List.concat_map reads_of launches))
  in
  let workgroups = List.combine reads (Codegen.workgroups ?lowered reads) in
  let split e (_, ren) =
    let of_target ((b, ren'), w) = if ren' == ren then Some (b, w) else None in
    split_read ~read:(List.filter_map of_target workgroups) ren e
  in
  let rec entries linear =
    replace linear ~src:(List.concat_map entry (src linear))
  and entry e =
    match op e with
    | Op.Linear -> [ entries e ]
    | Op.End | Op.Backedge ->
        let repeated =
          match entry (nth e 0) with
          | [ x ] -> x
          | split -> v Op.Linear ~src:split
        in
        [ with_first e repeated ]
    | _ -> Option.fold ~none:[ e ] ~some:(split e) (List.assq_opt e launches)
  in
  entries linear

(* Samples *)

(* [u], an expression of the ranges [env] holds the trips of and of variables,
   evaluated. *)
let evaluated env u =
  let value x =
    match (op x, arg x) with
    | Op.Range, _ -> Option.map (int ~dtype:(dtype x)) (List.assq_opt x env)
    | Op.Param, Param { bound = Some b; _ } when is_variable x ->
        Some (const ~dtype:(dtype x) (b :> Dtype.const))
    | Op.Param, _ when is_variable x -> (
        match (vmin x, vmax x) with
        | `Int lo, `Int hi ->
            let middle = Bigint.(to_int (floordiv (lo + hi) (of_int 2))) in
            Some (int ~dtype:(dtype x) middle)
        | _ -> None)
    | _ -> None
  in
  let subs =
    List.filter_map
      (fun x -> Option.map (fun c -> (x, c)) (value x))
      (toposort ~calls:Skip u)
  in
  sym_infer (Sym (substitute ~calls:Skip ~pass:Once u subs)) []

(* Each call of [linear] that some run makes, in order, with the trips of the
   ranges around it: the middle one of an end's range, and the first of a back
   edge's, whose flag is tested before each trip. *)
let running linear =
  (* [e]'s calls on [calls], last first, in the trips [env]. *)
  let rec entry env calls e =
    match op e with
    | Op.Linear -> List.fold_left (entry env) calls (src e)
    | Op.End ->
        let middle n = (n - 1) / 2 in
        trips ~at:middle env calls (nth e 0) (List.tl (src e))
    | Op.Backedge ->
        let ranges = List.filter (fun r -> op r = Op.Range) [ nth e 1 ] in
        trips ~at:(Fun.const 0) env calls (nth e 0) ranges
    | _ ->
        let c = without_after e in
        if op c = Op.Call then (c, env) :: calls else calls
  (* [e]'s, in the trip [at n] of each of [ranges], of [n] trips. *)
  and trips ~at env calls e = function
    | [] -> entry env calls e
    | r :: ranges ->
        let n = evaluated env (nth r 0) in
        if n <= 0 then calls else trips ~at ((r, at n) :: env) calls e ranges
  in
  List.rev (entry [] [] linear)

(* The values the call [c] passes its kernel's scalars, a launch's members'
   variables included, where the ranges around it are at the trips [env]
   holds. *)
let call_samples env c : Search.samples =
  let b = body c in
  let named v = Option.is_some (param_arg_of v).name in
  let members =
    if not (Shape.is_launch b) then []
    else
      List.concat_map (fun m -> List.filter named (variables (body m))) (src b)
  in
  let sample v =
    let x = evaluated env (Hcq2.call_value c v) in
    match param_arg_of v with
    | { name = Some n; _ } -> Either.Right (n, x)
    | { slot; _ } -> Either.Left (slot, x)
  in
  let args, vars = List.partition_map sample (variables b @ members) in
  { args; vars }

(* The samples of each program key of [calls] that asks for a search, those of
   its first call in [linear] that some run makes. *)
let samples targets linear calls =
  let compiled = Tbl.create 64 in
  List.iter (fun (c, a) -> Tbl.replace compiled c a) calls;
  let runs (c, env) = List.map (fun c -> (c, env)) (program_calls targets c) in
  List.fold_left
    (fun acc (c, env) ->
      match Tbl.find_opt compiled c with
      | Some (ast, ren) when Codegen.searched_width ast > 0 ->
          let key = Codegen.program_key ast ren in
          if List.mem_assoc key acc then acc
          else (key, call_samples env c) :: acc
      | Some _ | None -> acc)
    []
    (List.concat_map runs (running linear))

(* The kernel [b], or each member of the launch [b], whose own sink no search
   optimises, asking for a beam search of the width [f w] in place of [w]. *)
let with_beam f b =
  let kernel b =
    match arg b with
    | Kernel k -> replace b ~arg:(Kernel { k with beam = f k.beam })
    | _ -> b
  in
  if not (Shape.is_launch b) then kernel b
  else
    let member m = with_first m (kernel (body m)) in
    replace b ~src:(List.map member (src b))

(* The kernel [ast] for [ren], asking for no search where no call of its key
   that a run makes passes it values, which [samples] holds: its program is then
   kept apart from the searched one, which a compile whose calls run makes. *)
let unsampled samples (ast, ren) =
  let sampled () = List.mem_assoc (Codegen.program_key ast ren) samples in
  if Codegen.searched_width ast = 0 || sampled () then (ast, ren)
  else (with_beam (Fun.const 0) ast, ren)

let lower_and_compile ?search ~targets linear =
  (* The kernels the splits lower for their threads, kept for their programs. *)
  let lowered = Codegen.lowered () in
  let linear = split_launches ~lowered targets linear in
  let called = calls linear in
  let calls =
    to_compile targets (List.concat_map (program_calls targets) called)
  in
  let samples, calls =
    match search with
    | None -> ([], calls)
    | Some _ ->
        let samples = samples targets linear calls in
        (samples, List.map (fun (c, k) -> (c, unsampled samples k)) calls)
  in
  (* A program made or kept on disk is read on the calling domain: a read took
     0.4 to 0.5 ms on fudge, less than a domain's start and the collections it
     then joins, so a schedule whose programs are all made or kept spawns no
     domain. *)
  Codegen.to_programs ?beam:search ~samples ~lowered (List.map snd calls);
  (* Each kernel now finds its program kept. *)
  let programs = Tbl.create 64 in
  let make (c, (ast, ren)) =
    let key = Codegen.program_key ast ren in
    let samples = List.assoc_opt key samples in
    let prg = Codegen.to_program ?beam:search ?samples ast ren in
    note prg key ast ren;
    Tbl.replace programs c prg
  in
  List.iter make calls;
  (* A launch that stays whole calls the programs of its members' calls, on its
     own parameters. *)
  let compiled c =
    let b = body c in
    match Tbl.find_opt programs c with
    | Some prg -> Some (c, with_first c prg)
    | None when Shape.is_launch b ->
        let member m call =
          Option.fold ~none:m ~some:(with_first m) (Tbl.find_opt programs call)
        in
        let members = List.map2 member (src b) (Shape.launch_members c) in
        Some (c, with_first c (replace b ~src:members))
    | None -> None
  in
  let changed = List.filter (fun (c, c') -> c != c') in
  substitute ~calls:Skip ~pass:Fixed_point linear
    (changed (List.filter_map compiled called))

(* Compiling schedules *)

(* A kernel that asks for no beam search asks for one of the setting's width. *)
let pm_beam width =
  let widened w = if w = 0 then width else w in
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule
          (Upat.op ~name:"call" ~allow_any_len:true
             ~src:[ Upat.op ~name:"sink" Op.Sink ]
             Op.Call)
          (fun m ->
            let call = m "call" in
            let searched = with_first call (with_beam widened (m "sink")) in
            (* Nodes are hash-consed: a call none of whose kernels changed is
               [call] itself. *)
            if searched == call then None else Some searched);
      ])

(* [linear] with the storage it allocates numbered by its order, from [-1] down,
   so that equal schedules compile to equal ones. A link makes storage anew for
   each. *)
let canonical_alloc_slots linear =
  let allocated u = op u = Op.Alloc && addrspace u = Some Dtype.Global in
  let slot i u =
    (u, replace u ~arg:(Param { (param_arg_of u) with slot = -1 - i }))
  in
  substitute ~calls:Skip ~pass:Once linear
    (List.mapi slot (List.filter allocated (toposort ~calls:Skip linear)))

let compile_linear ?search ~targets linear =
  let width = Setting.value Setting.beam in
  let linear =
    if width >= 1 then
      graph_rewrite ~calls:Skip ~pass:Once ~ctx:() linear
        (After_sources (pm_beam width))
    else linear
  in
  canonical_alloc_slots (lower_and_compile ?search ~targets linear)
