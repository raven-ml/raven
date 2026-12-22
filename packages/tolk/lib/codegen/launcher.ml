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
  {
    body = prg;
    slots = max nargs (free_slot [ Op.Param ] params);
    variables = variables k.split params;
    indices = [];
    split = Option.map (fun s -> (s, Dtype.Int64)) k.split;
    estimates = Option.get k.estimates;
  }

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

(* The sum of the members' estimates; a symbolic count is left out. *)
let sum_estimates members =
  let add a b =
    match (a, b) with
    | Int x, Int y -> Int (x + y)
    | Int x, Sym _ | Sym _, Int x -> Int x
    | Sym _, Sym _ -> Int 0
  in
  List.fold_left
    (fun (e : estimates) { estimates = m; _ } ->
      { ops = add e.ops m.ops; lds = add e.lds m.lds; mem = add e.mem m.mem })
    { ops = Int 0; lds = Int 0; mem = Int 0 }
    members

(* [f i first m c] for each member [m], the [i]th, and its call [c], [first]
   being the sum of the members' [count] before it. *)
let end_to_end count f members =
  let place (i, first) (m, c) = ((i + 1, first + count m), f i first m c) in
  snd (List.fold_left_map place (0, 0) members)

let total count = List.fold_left (fun n (m, _) -> n + count m) 0

(* The call of the member [m] for the launch's call [c] where [cond] holds: in a
   loop of one trip or none, of identity [id]. It passes [c]'s arguments, the
   variables the launch binds and [passed] of the trip, each in its slot, the
   last two in place of an argument that the member does not read, and then the
   trip, which keeps the call in its loop. Each member is a call of its own,
   since a call's storage argument is a parameter, which no selection picks: a
   launch's source grows with its members. The body is out of line: inlined, a
   compiler compiles it again at each call. *)
let call_where cond id m c passed =
  let trip =
    range ~axis_type:Loop (Sym O.(where cond (int 1) (int 0))) [ id ]
  in
  let args = Array.make m.slots (int 0) in
  List.iteri (Array.set args) (src_without_body c);
  (* What a program is passed is written in the loop, which keeps its call
     there. *)
  let kept = if is Op.Program m.body then int 0 else trip in
  List.iter (fun (slot, x) -> args.(slot) <- x) (m.variables @ passed kept);
  let args = Array.to_list args @ [ cast kept Dtype.Int32 ] in
  end_ (call ~precompile:true m.body args) [ trip ]

(* The loop's bound reads only the workgroup index where a member holds a
   barrier: such a member shares its launch only with members of as many threads
   ({!Compile}), as many as the launch's. *)
let in_workgroups k members =
  let workgroups m = Helpers.prod (sizes 'g' m)
  and threads m = Helpers.prod (sizes 'l' m) in
  let most = List.fold_left (fun n (m, _) -> max n (threads m)) 1 members in
  let g = range ~axis_type:Global (Int (total workgroups members)) [ 0 ]
  and l = range ~axis_type:Local (Int most) [ 1 ] in
  let place i first m c =
    let past = first + workgroups m in
    let its_groups = O.((g >= int first) land (g < int past)) in
    let inside =
      if threads m < most then O.(its_groups land (l < int (threads m)))
      else its_groups
    in
    let index trip i =
      let linear = if i.kind = 'g' then O.(g - int first + trip) else l in
      (i.slot, cast (decomposed linear (sizes i.kind m) i.axis) i.dtype)
    in
    call_where inside (i + 2) m c (fun trip -> List.map (index trip) m.indices)
  in
  let calls = end_to_end workgroups place members in
  Ops.sink ~kernel:k [ end_ (group calls) [ g; l ] ]

let in_blocks k slot members =
  let iterations m =
    match m.split with
    | Some ({ iterations = Int n; _ }, _) -> n
    | Some _ -> invalid_arg "a launch's member has a symbolic split"
    | None -> 1
  in
  let total = total iterations members in
  let names =
    List.concat_map
      (fun (m, _) ->
        List.filter_map (fun (_, v) -> (param_arg_of v).name) m.variables)
      members
  in
  let lo, hi =
    Blocks.bounds ~names slot Dtype.Int32 (`Int (Bigint.of_int total))
  in
  let place i first m c =
    let past = int (first + iterations m) and first = int first in
    let a = O.(where (lo < first) first lo)
    and z = O.(where (hi < past) hi past) in
    let bounds trip =
      let passed slot x dt = (slot, cast O.(x - first + trip) dt) in
      match m.split with
      | Some (s, dt) -> [ passed s.lo a dt; passed s.hi z dt ]
      | None -> []
    in
    call_where O.(a < z) (i + 1) m c bounds
  in
  let calls = end_to_end iterations place members in
  let split = { iterations = Int total; lo = slot; hi = slot + 1 } in
  Ops.sink ~kernel:{ k with split = Some split } [ group calls ]

let program (ren : Renderer.t) launch members =
  let k = match arg launch with Kernel k -> k | _ -> assert false in
  let k =
    { k with optimized = true; estimates = Some (sum_estimates members) }
  in
  let calls = List.combine members (src launch) in
  if ren.has_local then in_workgroups k calls
  else
    let args = List.concat_map src_without_body (src launch) in
    in_blocks k (free_slot [ Op.Param ] args) calls
