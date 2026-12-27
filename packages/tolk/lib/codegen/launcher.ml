(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Members *)

(* A hardware index: its kind, ['g'] for a workgroup's and ['l'] for a thread's,
   axis and size, and the slot and type of the parameter that stands for it. *)
type index = {
  kind : char;
  axis : int;
  size : int;
  slot : int;
  dtype : Dtype.t;
}

type indexed = {
  low : t;
  params : t list;
  specials : t list; (* the hardware indices of [low] *)
  indices : index list; (* what stands for each of [specials] *)
  slots : int; (* the slots the body takes *)
  sink : t;
}

type member = {
  body : t;
  slots : int; (* the slots the body takes *)
  arguments : t list; (* a program's parameters, in the order it takes them *)
  variables : (int * t) list; (* each named variable's slot and the variable *)
  indices : index list;
  split : (split * Dtype.t) option; (* with its bounds' type *)
  estimates : estimates;
}

let index_of slot u =
  let name = match arg u with String s -> s | _ -> assert false in
  if not (is_literal (nth u 0)) then
    invalid_arg "a launch's member has a symbolic launch dimension";
  {
    kind = name.[0];
    axis = Char.code name.[String.length name - 1] - Char.code '0';
    size = Dtype.Value.to_int (vmax u) + 1;
    slot;
    dtype = dtype u;
  }

let indexed ~nargs low =
  let nodes = toposort ~calls:Skip low in
  let params = List.filter (is Op.Param) nodes
  and specials = List.filter (is Op.Special) nodes in
  let first = max nargs (free_slot [ Op.Param ] params) in
  let indices = List.mapi (fun i u -> index_of (first + i) u) specials in
  let as_param u { slot; dtype; _ } =
    (u, param ~vmin_vmax:(vmin u, vmax u) ~addrspace:Dtype.Alu slot dtype)
  in
  let subs = List.map2 as_param specials indices in
  {
    low;
    params;
    specials;
    indices;
    slots = first + List.length indices;
    sink =
      (if subs = [] then low else substitute ~calls:Skip ~pass:Once low subs);
  }

let sink i = i.sink

(* The named variables among the parameters [params] of a kernel of split
   [split], each with its slot. A variable is passed as the launch's, which a
   run binds. *)
let variables split params =
  let variable p =
    let a = param_arg_of p in
    let is_bound (s : split) = a.slot = s.lo || a.slot = s.hi in
    if
      a.name = None
      || addrspace p <> Some Dtype.Alu
      || Option.fold ~none:false ~some:is_bound split
    then None
    else Some (a.slot, replace p ~arg:(Param { a with slot = -1 }))
  in
  List.filter_map variable params

let member { low; params; specials; indices; slots; _ } body =
  let k = match arg low with Kernel k -> k | _ -> assert false in
  let slot_of p = (param_arg_of p).slot in
  let split =
    Option.map
      (fun (s : split) ->
        let lo = List.find_opt (fun p -> slot_of p = s.lo) params in
        (s, Option.fold ~none:Dtype.Int32 ~some:dtype lo))
      k.split
  in
  {
    body;
    slots;
    arguments = [];
    variables = variables k.split params;
    indices;
    split;
    (* The member's hardware indices are now parameters, which count no
       iterations: its lines count under the indices they replace, as its own
       program's do, so that the launch states its members' work. *)
    estimates = Blocks.estimates k (specials @ src body);
  }

let of_program ~nargs prg =
  let k = match arg (nth prg 0) with Kernel k -> k | _ -> assert false
  and params = kernel_params prg in
  let first = max nargs (free_slot [ Op.Param ] params) in
  (* A host's program has a loop's iterations where a GPU's has workgroups. *)
  let indices = if Option.is_some k.split then [] else Gpu.indices prg in
  let index_of i (index, size) =
    let kind, axis =
      match (index : Gpu.index) with Thread n -> ('l', n) | Block n -> ('g', n)
    in
    { kind; axis; size; slot = first + i; dtype = Dtype.Int32 }
  in
  {
    body = prg;
    slots = first + List.length indices;
    arguments = params;
    variables = variables k.split params;
    indices = List.mapi index_of indices;
    split = Option.map (fun s -> (s, Dtype.Int64)) k.split;
    estimates = Option.get k.estimates;
  }

(* Runs of members

   On a GPU a launch passes the arguments of each program after another's, laid
   as the program alone lays them: [block]s, each starting at a multiple of the
   largest argument's size. So the calls of one program are a [run] of equal
   blocks and equal counts of workgroups, end to end: one call of the program
   reaches each by its number. *)

type run = { member : member; calls : t list }

let largest_argument = 8

let bytes_of params =
  let past n (at, dt) = max n (at + Dtype.itemsize dt) in
  List.fold_left past 0 (Renderer.Tiny_elf.layout params)

let block_bytes params = Helpers.round_up (bytes_of params) largest_argument
let argument_bytes prg = block_bytes (kernel_params prg)

(* The arguments of [m]'s program as the launch's own, which its call [c] of the
   launch passes, and the variables that a run binds. The last repeats up to the
   next block's start. *)
let block m c =
  let args = Array.of_list (src_without_body c) in
  let passed p =
    let a = param_arg_of p in
    let x =
      match List.assoc_opt a.slot m.variables with
      | Some variable -> variable
      | None -> args.(a.slot)
    in
    let { slot; name; _ } = param_arg_of x in
    replace p ~arg:(Param { a with slot; name })
  in
  let rec filled params =
    if bytes_of params mod largest_argument = 0 then params
    else filled (params @ [ List.hd (List.rev params) ])
  in
  filled (List.map passed m.arguments)

(* The calls of each of [members], in the order of their first. *)
let runs members =
  let add runs (m, c) =
    if List.mem_assq m runs then
      List.map (fun (m', cs) -> (m', if m' == m then c :: cs else cs)) runs
    else (m, [ c ]) :: runs
  in
  List.fold_left add [] members
  |> List.rev_map (fun (member, calls) -> { member; calls = List.rev calls })

(* What the launch [launch] of the programs [runs] takes. *)
let taken launch runs =
  let blocks { member; calls } = List.concat_map (block member) calls in
  let called { member; calls } =
    List.map (fun c -> replace c ~src:(member.body :: src_without_body c)) calls
  in
  let launch = replace launch ~src:(List.concat_map called runs) in
  { (program_info_of_sink launch) with params = List.concat_map blocks runs }

let sizes kind m =
  let size axis =
    match List.find_opt (fun i -> i.kind = kind && i.axis = axis) m.indices with
    | Some i -> i.size
    | None -> 1
  in
  List.init 3 size

(* The index on [axis] of [sizes] of the linear index [i], the first axis
   fastest. *)
let decomposed i sizes axis =
  let below = Helpers.prod (List.filteri (fun k _ -> k < axis) sizes)
  and rest = Helpers.prod (List.filteri (fun k _ -> k >= axis) sizes) in
  let size = List.nth sizes axis in
  let i = if below = 1 then i else O.(i // int below) in
  if size = rest then i else O.(i % int size)

(* Launches *)

(* The greatest a count can be: a run alone knows a symbolic one, and one past
   an [int] is a constant node. *)
let greatest = function
  | Int n -> n
  | Sym u -> (
      match vmax u with
      | `Int n when Bigint.fits_int n -> Bigint.to_int n
      | _ -> max_int)

(* The sum of the members' estimates, each at its greatest, at most
   [max_int]. *)
let sum_estimates members =
  let sum count =
    let add n m = if n > max_int - count m then max_int else n + count m in
    Int (List.fold_left add 0 members)
  in
  {
    ops = sum (fun m -> greatest m.estimates.ops);
    lds = sum (fun m -> greatest m.estimates.lds);
    mem = sum (fun m -> greatest m.estimates.mem);
  }

(* [f i first x] for each [x] of [xs], the [i]th, [first] being the sum of the
   [count]s before it. *)
let end_to_end count f xs =
  let place (i, first) x = ((i + 1, first + count x), f i first x) in
  snd (List.fold_left_map place (0, 0) xs)

let total count = List.fold_left (fun n x -> n + count x) 0

(* The call [f trip] where [cond] holds: in a loop of one trip or none, of
   identity [id]. *)
let where_holds cond id f =
  let trip =
    range ~axis_type:Loop (Sym O.(where cond (int 1) (int 0))) [ id ]
  in
  end_ (f trip) [ trip ]

(* The call of the member [m] for the launch's call [c]. It passes [c]'s
   arguments, the variables the launch binds and [passed], each in its slot, the
   last two in place of an argument that the member does not read. A body also
   takes the trip, which keeps the call in its loop. Each member is a call of
   its own, since a call's storage argument is a parameter, which no selection
   picks: a launch's source grows with its members. The body is out of line:
   inlined, a compiler compiles it again at each call. *)
let call_of m c passed trip =
  let args = Array.make m.slots (int 0) in
  List.iteri (Array.set args) (src_without_body c);
  List.iter (fun (slot, x) -> args.(slot) <- x) (m.variables @ passed);
  let kept = if is Op.Program m.body then [] else [ cast trip Dtype.Int32 ] in
  call ~precompile:true m.body (Array.to_list args @ kept)

let threads m = Helpers.prod (sizes 'l' m)

(* The threads of the launch's workgroups. *)
let most_threads runs =
  List.fold_left (fun n r -> max n (threads r.member)) 1 runs

(* A program's call passes the byte where its arguments start, then its indices.
   A body's is a run of its own.

   The loop's bound reads only the workgroup index where a member holds a
   barrier: such a member shares its launch only with members of as many threads
   ({!Compile}), as many as the launch's. *)
let in_workgroups k runs =
  let own_groups m = Helpers.prod (sizes 'g' m) in
  let count r = List.length r.calls in
  let workgroups r = count r * own_groups r.member in
  let most = most_threads runs in
  let g = range ~axis_type:Global (Int (total workgroups runs)) [ 0 ]
  and l = range ~axis_type:Local (Int most) [ 1 ] in
  let bytes r = block_bytes r.member.arguments in
  let starts =
    end_to_end (fun r -> count r * bytes r) (fun _ at _ -> at) runs
    |> Array.of_list
  in
  let place i first r =
    let m = r.member in
    let past = first + workgroups r in
    let its_groups = O.((g >= int first) land (g < int past)) in
    let inside =
      if threads m < most then O.(its_groups land (l < int (threads m)))
      else its_groups
    in
    let indices of_run =
      let own = int (own_groups m) in
      let group = if count r = 1 then of_run else O.(of_run % own) in
      let index i =
        let linear = if i.kind = 'g' then group else l in
        cast (decomposed linear (sizes i.kind m) i.axis) i.dtype
      in
      List.map index m.indices
    in
    where_holds inside (i + 2) (fun trip ->
        match r.calls with
        | [ c ] when not (is Op.Program m.body) ->
            let given = indices O.(g - int first + trip) in
            let slots = List.map (fun i -> i.slot) m.indices in
            call_of m c (List.combine slots given) trip
        | _ ->
            let of_run = O.(g - int first) in
            let number = O.(of_run // int (own_groups m)) in
            let start =
              if count r = 1 then int starts.(i)
              else O.(int starts.(i) + (number * int (bytes r)))
            in
            (* Written in the loop, which keeps the call there. *)
            let start = after (cast start Dtype.Int32) [ trip ] in
            call ~precompile:true m.body (start :: indices of_run))
  in
  let calls = end_to_end workgroups place runs in
  Ops.sink ~kernel:k [ end_ (group calls) [ g; l ] ]

let iterations m =
  match m.split with
  | Some ({ iterations = Int n; _ }, _) -> n
  | Some _ -> invalid_arg "a launch's member has a symbolic split"
  | None -> 1

let work (e : estimates) =
  Blocks.work ~ops:(greatest e.ops) ~bytes:(greatest e.mem)

(* The operations that an iteration of the member [m] counts: its share of the
   member's estimated work, at least one and at most a block's, as an iteration
   runs in one block. The cap bounds what an estimate past the truth takes from
   the other members' blocks: a loop bounded by a loaded value or a variable
   counts its greatest trips, and a store that its gate skips counts whole. *)
let work_of_iteration m =
  max 1 (min (work m.estimates / iterations m) Blocks.block_work)

(* The launch's loop counts blocks, equal runs of the operations of the members'
   iterations laid end to end: a member of few heavy iterations fills as many
   blocks as its work does. An iteration runs in the block of its first
   operation. The engine runs as many blocks as the launch's estimates [k] holds
   are worth ({!Blocks.work}), less than the members' apart where one is heavy
   in operations and another in bytes: past them it would run several blocks of
   the loop as one, and leave threads without work. *)
let in_blocks (k : kernel_info) slot members =
  let operations (m, _) = iterations m * work_of_iteration m in
  let total = total operations members in
  let stated = Option.fold ~none:total ~some:work k.estimates in
  let blocks = max 1 (min total stated / Blocks.block_work) in
  let size = ((total - 1) / blocks) + 1 in
  let names =
    List.concat_map
      (fun (m, _) ->
        List.filter_map (fun (_, v) -> (param_arg_of v).name) m.variables)
      members
  in
  (* 32 bits hold the operations up to the last block's end, fewer than its
     blocks past the launch's, and what rounds them to iterations. *)
  let dtype = if total <= 1 lsl 30 then Dtype.Int32 else Int64 in
  let lo, hi = Blocks.bounds ~names slot dtype (`Int (Bigint.of_int blocks)) in
  let from = O.(lo * int size) and till = O.(hi * int size) in
  let place i start (m, c) =
    let each = work_of_iteration m in
    (* Its iterations are numbered from the launch's start, as if members alike
       were all before it: so those that are read one count of the iterations
       that start before a block. *)
    let first = start / each in
    let before x =
      let rounded = each - 1 - (start mod each) in
      div ~rounding:`Trunc O.(x + int rounded) (int each)
    in
    let a = before from and z = before till in
    let past = int (first + iterations m) and first = int first in
    let a = O.(where (a < first) first a) and z = O.(where (z < past) z past) in
    let bounds trip =
      (* A body's bounds are written in its loop. *)
      let passed x dt =
        let x = O.(x - first) in
        cast (if is Op.Program m.body then x else O.(x + trip)) dt
      in
      match m.split with
      | Some (s, dt) -> [ (s.lo, passed a dt); (s.hi, passed z dt) ]
      | None -> []
    in
    where_holds O.(a < z) (i + 1) (fun trip -> call_of m c (bounds trip) trip)
  in
  let calls = end_to_end operations place members in
  let split = { iterations = Int blocks; lo = slot; hi = slot + 1 } in
  Ops.sink ~kernel:{ k with split = Some split } [ group calls ]

let check_joined (isa : Isa.t) runs =
  let threads = most_threads runs in
  let check { member = { body; _ }; _ } =
    match arg (nth body 0) with
    | Kernel k when not (isa.joins body ~threads) ->
        Printf.ksprintf invalid_arg
          "the launch's member %s cannot run in workgroups of %d threads"
          (function_name k) threads
    | _ -> ()
  in
  List.iter check runs

let program (ren : Renderer.t) launch members =
  let k = match arg launch with Kernel k -> k | _ -> assert false in
  let k =
    { k with optimized = true; estimates = Some (sum_estimates members) }
  in
  let calls = List.combine members (src launch) in
  let alone (member, c) = { member; calls = [ c ] } in
  if not ren.has_local then
    let args = List.concat_map src_without_body (src launch) in
    (in_blocks k (free_slot [ Op.Param ] args) calls, None)
  else
    match ren.output with
    | Source _ -> (in_workgroups k (List.map alone calls), None)
    | Instructions isa ->
        let runs = runs calls in
        check_joined isa runs;
        (in_workgroups k runs, Some (taken launch runs))
