(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Calls *)

let get_call_arg_uops call =
  List.filter (fun s -> addrspace s <> Some Dtype.Alu) (src_without_body call)

(* What [call] gives its program's scalar parameter [v]: a nameless parameter,
   its argument in its slot; a variable, the variable [call] binds to its name,
   whose value is a default the run's binding of its name overrides, or else
   the variable a run binds. *)
let call_value call v =
  let args = src_without_body call in
  match arg v with
  | Param { name = None; slot; _ } -> List.nth args slot
  | Param p -> (
      let binds s = is_bound_var s && expr s = expr v in
      match List.find_opt binds args with
      | Some b -> b
      | None -> replace v ~arg:(Param { p with slot = -1 }))
  | _ -> v

let call_values call u =
  let scalar v = op v = Op.Param && addrspace v = Some Dtype.Alu in
  let subs =
    List.map
      (fun v -> (v, call_value call v))
      (List.filter scalar (toposort ~calls:Skip u))
  in
  substitute ~calls:Skip ~pass:Once u subs

let get_call_kernel_args call prg =
  let args = src_without_body call in
  let value =
    match arg (nth prg 0) with
    | Kernel { split = Some s; _ } -> (
        (* A split program a queue launches runs one block, the whole loop. *)
        let iterations =
          match s.iterations with
          | Int n -> const (`Int (Bigint.of_int n))
          | Sym n -> call_values call n
        in
        fun v ->
          match arg v with
          | Param { slot; _ } when slot = s.lo -> const (`Int Bigint.zero)
          | Param { slot; _ } when slot = s.hi -> iterations
          | _ -> call_value call v)
    | _ -> call_value call
  in
  List.map
    (fun p ->
      match arg p with
      | Param { addrspace = Dtype.Alu; _ } -> value p
      | Param { slot; _ } -> List.nth args slot
      | _ -> invalid_arg "get_call_kernel_args: a parameter is no Param")
    (kernel_params prg)

let get_call_outs_ins call =
  let ast = body call in
  match (op ast, arg ast) with
  | Op.Program, Program p -> (p.outs, p.ins)
  | Op.Store, _ -> ([ 0 ], [ 1 ])
  | _ -> ([], [])

let devices u = Option.to_list (device u)

let bytes_of u = Sint.(numel u * Int (Dtype.itemsize (dtype u)))

let get_call_name ?(var_vals = []) call bufs =
  let size u = Helpers.size_to_str (sym_infer (bytes_of u) var_vals) in
  let dev_str u =
    String.concat ", "
      (List.map (fun d -> String.sub d 0 (min 7 (String.length d))) (devices u))
  in
  let ast = body call in
  match (op ast, arg (nth ast 0)) with
  | Op.Program, Kernel k -> k.name
  | Op.Store, _ ->
      Helpers.colored Helpers.Yellow
        (Printf.sprintf "copy %10s, %7s <- %-7s"
           (size (List.hd (get_call_arg_uops call)))
           (dev_str (List.nth bufs 0))
           (dev_str (List.nth bufs 1)))
  | _ -> invalid_arg "get_call_name names programs and copies"

(* Stat *)

let estimate_uop call =
  let call = without_after call in
  let ast = body call in
  match op ast with
  | Op.Program -> (
      match arg (nth ast 0) with
      | Kernel { estimates = Some e; _ } -> e
      | _ -> Renderer.Estimates.zero)
  | Op.Store ->
      let nbytes = bytes_of (nth call 1) in
      { Renderer.Estimates.zero with lds = nbytes; mem = nbytes }
  | _ -> Renderer.Estimates.zero

(* Parallel lowering and compilation *)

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

let get_call_to_compile targets c =
  let ast = body c in
  match (op ast, arg ast) with
  | Op.Sink, Kernel _ ->
      (* A kernel's parameters name no device: it runs on its call's first
         storage argument's, as the engine launches it. *)
      let d =
        match Option.bind (List.nth_opt (get_call_arg_uops c) 0) device with
        | Some d -> d
        | None -> invalid_arg "a kernel's first storage needs a device"
      in
      let t = targets d in
      let r = Result.fold ~ok:Fun.id ~error:invalid_arg (Device.renderer t) in
      computable d r ast;
      Some (ast, r)
  | _ -> None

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

(* [prg]'s linearized sink names its kernel as optimisation named it. *)
let note prg key ast renderer =
  match (Domain.DLS.get found, arg (nth prg 0)) with
  | Some l, Kernel k ->
      l := { name = k.name; key; ast; renderer; opts = k.applied_opts } :: !l
  | Some _, _ | None, _ -> ()

(* What a target can run

   A launch the schedule made runs on one device, and its members run in any
   order, so any subset of them is a launch, and a launch a target can't run as
   one becomes several, in order. A member whose kernel fixes its threads, or
   reduces, may make it share values between the threads of a workgroup through
   workgroup memory and barriers, which every thread of the workgroup must
   reach. A launch's threads are the most any member has, and it selects a
   member of as many threads by the workgroup index alone, the same for every
   thread of a workgroup: such a member joins only members of as many threads,
   read from their lowered kernels ({!Codegen.workgroup}), and runs alone where
   its target can't declare workgroup memory there. A member that asks for a
   beam search on a target with workgroups has the threads its search finds, so
   it joins only members of its kernel. A member placed wrongly is refused when
   its launch is lowered ({!Uniform.check}). On a target without workgroups, all
   such members join one class. Any other member joins every such member of its
   device.

   A class of members then splits by what the renderer's program holds
   ({!Renderer.t.launch_members}, {!Renderer.t.launch_args}), with at most [n]
   buffers where {!Setting.max_kernel_buffers} is [n] above [0], and by its
   bodies' workgroup memory, each body declaring its own, at most
   {!Renderer.t.shared_max} bytes. Alike members make alike launches, one
   program.

   Kernels are lowered for their threads only for a launch holding members of
   several kernels that hold threads, on a target with workgroups: members of
   one kernel have its threads, and their body's memory is what the kernel
   declares alone. *)

let holds_threads b =
  Postrange.threads_fixed b
  || List.exists (fun u -> op u = Op.Reduce) (toposort ~calls:Enter b)

let launched = function [ m ] -> m | ms -> Shape.launch ms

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

(* The members [ms], in order, as launches that [ren] can run, the body of a
   kernel [b] declaring [memory b] bytes of workgroup memory. *)
let fitted ?(memory = fun _ -> 0) (ren : Renderer.t) ms =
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
  List.rev_map List.rev
    (List.fold_left
       (fun acc m ->
         match acc with
         | cur :: rest when fits (m :: cur) -> (m :: cur) :: rest
         | _ -> [ m ] :: acc)
       [] ms)

(* The class of a launch's member: one that holds no threads; one that does, by
   its count of threads; or one that asks for a search, by its kernel. *)
type class_key = Free | Threads of int | Searched of Ops.t

let same_class k k' =
  match (k, k') with
  | Free, Free -> true
  | Threads n, Threads n' -> n = n'
  | Searched b, Searched b' -> b == b'
  | _ -> false

(* Whether the kernel [b] asks for a beam search, whose threads are known only
   once it is searched. *)
let searched b = match arg b with Kernel k -> k.beam > 0 | _ -> false

(* The kernels whose threads and memory the split of the launch [e] for [ren]
   reads: those of its members that hold threads and ask for no search, where
   they are several, on a target with workgroups that a launch's members may
   declare. *)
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
   the threads and memory of the kernels [read] holds read already. *)
let split_read ?lowered ~read (ren : Renderer.t) e =
  let ms = Shape.launch_members e in
  let holding = List.filter (fun m -> holds_threads (body m)) ms in
  let counted =
    List.filter (fun m -> not (ren.has_local && searched (body m))) holding
  in
  let kernels = List.sort_uniq Ops.compare (List.map member_kernel counted) in
  let reads = ren.has_local && List.compare_length_with kernels 1 > 0 in
  let workgroups = ref read in
  let workgroup b =
    if not reads then (0, 0)
    else
      match List.assq_opt b !workgroups with
      | Some w -> w
      | None ->
          let w = Codegen.workgroup ?lowered b ren in
          workgroups := (b, w) :: !workgroups;
          w
  in
  let key m =
    let b = member_kernel m in
    if not (List.memq m holding) then Free
    else if ren.has_local && searched b then Searched b
    else Threads (fst (workgroup b))
  in
  let alone = ref [] and classes = ref [] in
  List.iter
    (fun m ->
      if List.memq m holding && not ren.launch_locals then alone := m :: !alone
      else
        let k = key m in
        match List.find_opt (fun (k', _) -> same_class k k') !classes with
        | Some (_, ms) -> ms := m :: !ms
        | None -> classes := (k, ref [ m ]) :: !classes)
    ms;
  let memory b = snd (workgroup b) in
  List.rev !alone
  @ List.concat_map
      (fun (k, ms) ->
        let ms = List.rev !ms in
        let fitted =
          match k with Threads _ -> fitted ~memory ren ms | _ -> fitted ren ms
        in
        List.map launched fitted)
      (List.rev !classes)

let split_launch ?lowered ren e = split_read ?lowered ~read:[] ren e

(* [linear] with each launch as launches its target can run, in loops too. The
   kernels whose threads the splits read are read first, on several domains
   ({!Codegen.workgroups}), as programs are made: from no cache each is lowered
   there, in place of the program that then takes its lowering. *)
let split_launches ?lowered targets linear =
  let launches =
    List.filter_map
      (fun c ->
        if op c <> Op.Call || not (Shape.is_launch (body c)) then None
        else
          Option.map (fun (_, ren) -> (c, ren)) (get_call_to_compile targets c))
      (toposort ~calls:Skip linear)
  in
  let reads =
    List.fold_left
      (fun acc (c, ren) ->
        List.fold_left
          (fun acc b ->
            if List.exists (fun (b', r) -> b' == b && r == ren) acc then acc
            else (b, ren) :: acc)
          acc (read_kernels ren c))
      [] launches
    |> List.rev
  in
  let read = List.combine reads (Codegen.workgroups ?lowered reads) in
  let read_for ren =
    List.filter_map
      (fun ((b, r), w) -> if r == ren then Some (b, w) else None)
      read
  in
  let rec entries l = List.concat_map entry (src l)
  and entry e =
    match op e with
    | Op.Call when Shape.is_launch (body e) -> (
        match List.assq_opt e launches with
        | Some ren -> split_read ?lowered ~read:(read_for ren) ren e
        | None -> [ e ])
    | (Op.End | Op.Backedge) when op (nth e 0) = Op.Linear ->
        let body = nth e 0 in
        [ replace e ~src:(replace body ~src:(entries body) :: List.tl (src e)) ]
    | _ -> [ e ]
  in
  replace linear ~src:(entries linear)

(* Samples

   A beam search times a kernel's candidates on values one of its calls passes
   ({!Search.beam_search}). A call passes expressions of the ranges around it
   and of variables, which take the values of one run: each range the middle of
   the trips that every run making any trip makes, an end's range of [n] trips
   its trip [(n - 1) / 2] and a back edge's its first, since its flag is tested
   before each trip; each bound variable its value, and each other one the
   middle of its bounds, a value a run may bind. A range of no trips runs no
   call there, which then passes nothing. *)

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
   ranges around it. *)
let running linear =
  let rec entry env acc e =
    match op e with
    | Op.Linear -> List.fold_left (entry env) acc (src e)
    | Op.End ->
        let rec ranges env = function
          | [] -> entry env acc (nth e 0)
          | r :: rest ->
              let n = evaluated env (nth r 0) in
              if n <= 0 then acc else ranges ((r, (n - 1) / 2) :: env) rest
        in
        ranges env (List.tl (src e))
    | Op.Backedge ->
        let r = nth e 1 in
        if op r <> Op.Range then entry env acc (nth e 0)
        else if evaluated env (nth r 0) <= 0 then acc
        else entry ((r, 0) :: env) acc (nth e 0)
    | _ ->
        let c = without_after e in
        if op c = Op.Call then (c, env) :: acc else acc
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
    let x = evaluated env (call_value c v) in
    match param_arg_of v with
    | { name = Some n; _ } -> Either.Right (n, x)
    | { slot; _ } -> Either.Left (slot, x)
  in
  let args, vars = List.partition_map sample (variables b @ members) in
  { args; vars }

(* The samples of each program key of [calls] that asks for a search, those of
   its first call in [linear] that some run makes. *)
let samples linear calls =
  let compiled = Tbl.create 64 in
  List.iter (fun (c, a) -> Tbl.replace compiled c a) calls;
  List.fold_left
    (fun acc (c, env) ->
      match Tbl.find_opt compiled c with
      | Some (ast, ren) when Codegen.searched_width ast > 0 ->
          let key = Codegen.program_key ast ren in
          if List.mem_assoc key acc then acc
          else (key, call_samples env c) :: acc
      | Some _ | None -> acc)
    [] (running linear)

(* The kernel [b] asking for no beam search, as each member of the launch [b]
   does: the inverse of [with_beam]. *)
let unsearched b =
  let plain b =
    match arg b with
    | Kernel k when k.beam > 0 -> replace b ~arg:(Kernel { k with beam = 0 })
    | _ -> b
  in
  let member m = replace m ~src:(plain (nth m 0) :: List.tl (src m)) in
  let b = plain b in
  if Shape.is_launch b then replace b ~src:(List.map member (src b)) else b

(* The kernel [ast] for [ren], asking for no search where it asks for one and no
   call of its key that a run makes passes values [samples] holds: its program
   is then kept apart from the searched one, which a compile whose calls run
   makes. *)
let unsampled samples (ast, ren) =
  if Codegen.searched_width ast = 0 then (ast, ren)
  else if List.mem_assoc (Codegen.program_key ast ren) samples then (ast, ren)
  else (unsearched ast, ren)

let lower_and_compile ?search ~targets linear =
  (* The kernels the splits lower for their threads, kept for their programs. *)
  let lowered = Codegen.lowered () in
  let linear = split_launches ~lowered targets linear in
  let calls =
    List.filter_map
      (fun c ->
        if op c <> Op.Call then None
        else Option.map (fun a -> (c, a)) (get_call_to_compile targets c))
      (toposort ~calls:Skip linear)
  in
  (* Kernels of one program key take one program, whatever devices their
     calls' arguments lie on. A program made or kept on disk is read on the
     calling domain: a read took 0.4 to 0.5 ms on fudge, less than a domain's
     start and the collections it then joins, so a schedule whose programs are
     all made or kept spawns no domain. *)
  let samples, calls =
    match search with
    | None -> ([], calls)
    | Some _ ->
        let s = samples linear calls in
        (s, List.map (fun (c, a) -> (c, unsampled s a)) calls)
  in
  Codegen.to_programs ?beam:search ~samples ~lowered (List.map snd calls);
  (* Each kernel now finds its program kept. *)
  substitute ~calls:Skip ~pass:Fixed_point linear
    (List.map
       (fun (c, (ast, ren)) ->
         let key = Codegen.program_key ast ren in
         let samples = List.assoc_opt key samples in
         let prg = Codegen.to_program ?beam:search ?samples ast ren in
         note prg key ast ren;
         (c, replace c ~src:(prg :: List.tl (src c))))
       calls)

(* [c], a call of a kernel's sink, with the kernel asking for a beam search of
   [width] if it asks for none. *)
let with_beam width c =
  let sink = nth c 0 in
  match arg sink with
  | Kernel k when k.beam = 0 ->
      let sink = replace sink ~arg:(Kernel { k with beam = width }) in
      replace c ~src:(sink :: List.tl (src c))
  | _ -> c

(* A kernel that asks for no beam search asks for one of the setting's width.
   A launch's members are kernels, each optimised on its own, so each is
   searched; the launch, whose own sink no search optimises, is left alone. *)
let pm_beam width =
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule
          (Upat.op ~name:"call" ~allow_any_len:true
             ~src:[ Upat.op ~name:"sink" Op.Sink ]
             Op.Call)
          (fun m ->
            let call = m "call" and sink = m "sink" in
            let call' =
              if not (Shape.is_launch sink) then with_beam width call
              else
                let members = List.map (with_beam width) (src sink) in
                let sink = replace sink ~src:members in
                replace call ~src:(sink :: List.tl (src call))
            in
            (* Nodes are hash-consed: a call none of whose kernels changed is
               [call] itself. *)
            if call' == call then None else Some call');
      ])

let compile_linear ?search ~targets linear =
  let width = Setting.value Setting.beam in
  let linear =
    if width >= 1 then
      graph_rewrite ~calls:Skip ~pass:Once ~ctx:() linear
        (After_sources (pm_beam width))
    else linear
  in
  lower_and_compile ?search ~targets linear
