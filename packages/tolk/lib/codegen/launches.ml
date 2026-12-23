(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* One scan over the entries of each scope decides: the top level, and each
   loop's body. Entries are met in order, and a call that can be a member joins
   a group, which starts at its first call, or opens one.

   The two scopes weigh a move apart. At the top level the schedule keeps its
   order but for what a launch of many elements is for, the stores of one state,
   and for calls of one element: such a call moves past no first use of storage,
   so no life grows. A loop's body runs its calls every trip, so each launch
   saved there is saved every trip, and the memory plan holds the body's own
   storage within a trip for the whole loop ({!Memory}): a call joins wherever
   that costs the trip's peak no byte. A buffer of one element is left out of
   the weighing: a scalar's block of the arena is what a launch of calls of one
   element costs. *)

open Ops
open Shape

(* Whether the entry [e] is a loop over a body of calls. *)
let runs_linear e =
  match op e with
  | Op.End | Op.Backedge -> op (nth e 0) = Op.Linear
  | _ -> false

(* The storage an entry takes, without the values it is passed. *)
let storage_taken e =
  List.filter (fun b -> addrspace b <> Some Dtype.Alu) (Memory.taken e)

(* Interference *)

(* An entry's access to the bytes from [lo] to [hi] of the storage [base], with
   the numbers of the writes marked disjoint whose state it writes. *)
type access = { base : t; lo : int; hi : int; written : bool; marks : int list }

let interferes a b =
  (a.written || b.written) && a.lo < b.hi && b.lo < a.hi
  && not (List.exists (fun m -> List.mem m b.marks) a.marks)

let all_bytes = (0, max_int)

(* The bytes of its storage that the view [a] holds, or [None] where they are
   not constants or no run. *)
let rec view_range a =
  match op a with
  | Op.Buffer | Op.Alloc | Op.Extern | Op.Param -> Some all_bytes
  | Op.Bitcast -> view_range (nth a 0)
  | Op.Shrink -> (
      match (view_range (nth a 0), marg a) with
      | Some (start, _), Shrink [ (Int lo, Int n) ] ->
          let size = element_size a in
          Some (start + (lo * size), start + ((lo + n) * size))
      | _ -> None)
  | _ -> None

(* The accesses of the entry [e], which takes the storage [taken]. A call whose
   body does not show its writes writes each argument. *)
let accesses e taken =
  let calls_kernel = op e = Op.Call && is_kernel_sink (body e) in
  let whole base =
    let lo, hi = all_bytes in
    { base; lo; hi; written = true; marks = [] }
  in
  let written = if calls_kernel then written_params (body e) else None in
  let write = match arg e with Call c -> c.write | _ -> [] in
  let access i a =
    let base = storage_base a in
    if addrspace a = Some Dtype.Alu || not (List.memq base taken) then None
    else
      let lo, hi = Option.value (view_range a) ~default:all_bytes in
      let written = Option.fold ~none:true ~some:(List.mem i) written in
      let mark (number, at) = if at = i then Some number else None in
      Some { base; lo; hi; written; marks = List.filter_map mark write }
  in
  if not calls_kernel then List.map whole taken
  else List.filter_map Fun.id (List.mapi access (src_without_body e))

(* Members *)

(* What a kernel's ranges say of every call of it. *)
type ranges = {
  constant : bool;
      (* Whether all but its {!Axis_type.Loop}s have constant sizes. *)
  none : bool; (* Whether it has none: it computes one element. *)
}

(* An {!Axis_type.Loop} runs within a thread, and on the host within a block,
   whatever its count. Any other range may become a launch dimension, or on the
   host the loop its blocks split, whose count a launch must know when it is
   compiled. *)
let ranges_of kernel =
  let ranges =
    List.filter (fun u -> op u = Op.Range) (toposort ~calls:Skip kernel)
  in
  let constant r = is_loop_range r || op (nth r 0) = Op.Const in
  { constant = List.for_all constant ranges; none = ranges = [] }

(* The device of the entry [e], which takes the storage [taken], and its
   kernel's ranges, if [e] can be a member. [known] holds the ranges of the
   kernels met. *)
let member ~known e taken =
  if not (is_kernel_call ~precompile:false e) then None
  else
    let ranges =
      match Tbl.find_opt known (body e) with
      | Some ranges -> ranges
      | None ->
          let ranges = ranges_of (body e) in
          Tbl.replace known (body e) ranges;
          ranges
    in
    match
      List.sort_uniq (Option.compare String.compare) (List.map device taken)
    with
    | [ Some d ] when ranges.constant && not (Helpers.is_disk_device d) ->
        Some (d, ranges)
    | _ -> None

(* Storage *)

(* The bytes of their own storage that the entries hold on one device at each
   step, from each buffer's first use to its last, and the most a step held
   before any call moved. *)
type lane = { live : int array; peak : int }

type own = {
  taken : t list array; (* The buffers each entry takes. *)
  uses : int list Tbl.t;
      (* The steps that take each buffer weighed, those of moved calls moved. *)
  lanes : (string, lane) Hashtbl.t; (* Of each device with a buffer weighed. *)
}

(* The first and last of the steps [at]. *)
let life at = (List.fold_left Int.min max_int at, List.fold_left Int.max 0 at)

(* The storage of [entries] that a move weighs, where [taken] is the buffers
   each takes and [takers] the entries that take each. *)
let own_storage ~given entries taken takers =
  let weighed b at =
    (not (Tbl.mem given b))
    && (match at with [ i ] -> not (runs_linear entries.(i)) | _ -> true)
    && Option.fold ~none:false
         ~some:(fun d -> not (Helpers.is_disk_device d))
         (device b)
  in
  let uses = Tbl.create (Tbl.length takers) in
  Tbl.iter (fun b at -> if weighed b at then Tbl.replace uses b at) takers;
  let lives = Hashtbl.create 4 in
  let live_on d =
    match Hashtbl.find_opt lives d with
    | Some live -> live
    | None ->
        let live = Array.make (Array.length entries + 1) 0 in
        Hashtbl.replace lives d live;
        live
  in
  (* Each buffer adds its bytes at its first use and takes them back past its
     last: the bytes live at a step are the running sum. *)
  Tbl.iter
    (fun b at ->
      let live = live_on (Option.get (device b)) and first, last = life at in
      live.(first) <- live.(first) + Memory.bytes b;
      live.(last + 1) <- live.(last + 1) - Memory.bytes b)
    uses;
  let lanes = Hashtbl.create 4 in
  Hashtbl.iter
    (fun d live ->
      for s = 1 to Array.length live - 1 do
        live.(s) <- live.(s) + live.(s - 1)
      done;
      Hashtbl.replace lanes d { live; peak = Array.fold_left Int.max 0 live })
    lives;
  { taken; uses; lanes }

(* [within_peak own ~device i ~first ~last] is whether the steps from [first] to
   [last], before the call [i] of [device], would hold no more than the peak
   beside the buffers that [i] makes. The last reads that [i] would free earlier
   are left out. *)
let within_peak own ~device i =
  let made b =
    match Tbl.find_opt own.uses b with
    | Some at when fst (life at) >= i && max_numel b > 1 -> Memory.bytes b
    | _ -> 0
  in
  let made = List.fold_left (fun n b -> n + made b) 0 own.taken.(i) in
  if made = 0 then fun ~first:_ ~last:_ -> true
  else
    let { live; peak } = Hashtbl.find own.lanes device in
    let rec holds ~first ~last =
      last < first
      || (live.(last) + made <= peak && holds ~first ~last:(last - 1))
    in
    holds

(* Runs the call [i] of [device] at the step [at]: its buffers' uses move with
   it. *)
let move own ~device i at =
  let move_use b uses =
    let { live; _ } = Hashtbl.find own.lanes device in
    let add bytes (first, last) =
      for s = first to last do
        live.(s) <- live.(s) + bytes
      done
    in
    let moved = List.map (fun u -> if u = i then at else u) uses in
    add (-Memory.bytes b) (life uses);
    add (Memory.bytes b) (life moved);
    Tbl.replace own.uses b moved
  in
  List.iter
    (fun b -> Option.iter (move_use b) (Tbl.find_opt own.uses b))
    own.taken.(i)

(* Groups *)

(* Calls that run in parallel, at the step [first] of the first of them. *)
type group = { first : int; mutable calls : t list (* Last first. *) }

(* The earliest of the groups [gs], which are in order, from the step [from]
   on. *)
let first_from gs from =
  let rec search lo hi =
    if lo >= hi then lo
    else
      let mid = (lo + hi) / 2 in
      if (Dynarray.get gs mid).first < from then search (mid + 1) hi
      else search lo mid
  in
  let i = search 0 (Dynarray.length gs) in
  if i < Dynarray.length gs then Some (Dynarray.get gs i) else None

(* [gs], latest first, with [g] in its place. *)
let rec inserted g gs =
  match gs with
  | g' :: rest when g'.first > g.first -> g' :: inserted g rest
  | g' :: _ when g' == g -> gs
  | _ -> g :: gs

(* The scan of a scope, up to some entry. *)
type scan = {
  entries : t array;
  in_loop : bool; (* Whether the scope is a loop's body. *)
  given : unit Tbl.t; (* The storage whose life the entries do not decide. *)
  own : own;
  accessed : (access * int) list Tbl.t;
      (* The accesses to each storage, each with the step it runs at. *)
  writes : (access * int) list Tbl.t; (* Those that write. *)
  first_use : int Tbl.t; (* The first step that takes each storage. *)
  groups : (string, group Dynarray.t) Hashtbl.t; (* Of each device, in order. *)
  writers : group list Tbl.t; (* Those that write each storage, latest first. *)
  group_of : group option array; (* The group of each entry that is in one. *)
  mutable last_loop : int;
}

let scan ~in_loop ~given entries own =
  let n = Array.length entries in
  {
    entries;
    in_loop;
    given;
    own;
    accessed = Tbl.create n;
    writes = Tbl.create n;
    first_use = Tbl.create n;
    groups = Hashtbl.create 4;
    writers = Tbl.create n;
    group_of = Array.make n None;
    last_loop = -1;
  }

let groups_of s device =
  match Hashtbl.find_opt s.groups device with
  | Some gs -> gs
  | None ->
      let gs = Dynarray.create () in
      Hashtbl.replace s.groups device gs;
      gs

(* The last step so far that interferes with an entry of [accesses], or [-1]. *)
let last_conflict s accesses =
  let conflict last a =
    (* A read interferes with writes alone. *)
    let others =
      Tbl.listed (if a.written then s.accessed else s.writes) a.base
    in
    List.fold_left
      (fun last (b, at) -> if interferes a b then Int.max at last else last)
      last others
  in
  List.fold_left conflict (-1) accesses

(* The first step that the entry [i] can move up to with the life of no storage
   of [taken] growing, but for storage given or of one element: each one's first
   use, which is [i] for storage it makes. *)
let keeps_lives s i taken =
  let after from b =
    if Tbl.mem s.given b || max_numel b = 1 then from
    else Int.max from (Option.value (Tbl.find_opt s.first_use b) ~default:i)
  in
  List.fold_left after 0 taken

(* The earliest group from the step [from] on that writes storage of
   [written]. *)
let earliest_writer s written ~from =
  let rec earliest best = function
    | g :: rest when g.first >= from -> earliest (Some g) rest
    | _ -> best
  in
  let earlier best b =
    match (best, earliest None (Tbl.listed s.writers b)) with
    | Some g, Some g' -> Some (if g'.first < g.first then g' else g)
    | None, g | g, None -> g
  in
  List.fold_left earlier None written

(* The earliest group past the step [after] that the peak lets the call [i]
   join, every later one letting it too. *)
let earliest_within_peak s ~device i ~after =
  let gs = groups_of s device and within = within_peak s.own ~device i in
  let rec back j last best =
    if j < 0 then best
    else
      let g = Dynarray.get gs j in
      if g.first <= after || not (within ~first:g.first ~last) then best
      else back (j - 1) (g.first - 1) (Some g)
  in
  back (Dynarray.length gs - 1) (i - 1) None

(* The group of the entry just before the call [i], if it is the device's
   latest, starts past the step [after] and the peak lets [i] join it. *)
let just_before s ~device i ~after =
  match Dynarray.find_last (groups_of s device) with
  | Some g
    when Option.fold ~none:false ~some:(( == ) g) s.group_of.(i - 1)
         && g.first > after
         && within_peak s.own ~device i ~first:g.first ~last:(i - 1) ->
      Some g
  | _ -> None

(* The group that the call [i] of [device] joins, if any, [taken] being the
   storage it takes, [written] what it writes of it, and [after] the last step
   it interferes with. *)
let joined s ~device ranges i ~taken ~written ~after =
  (* A loop's own storage counts at no step, so the peak cannot judge a move
     across one. *)
  let past_loops = Int.max after s.last_loop in
  if s.in_loop then earliest_within_peak s ~device i ~after:past_loops
  else
    let from = Int.max (after + 1) (keeps_lives s i taken) in
    if ranges.none then first_from (groups_of s device) from
    else
      match earliest_writer s written ~from with
      | Some g -> Some g
      | None -> just_before s ~device i ~after:past_loops

(* Scans the entry [i]. *)
let visit ~known s i =
  let e = s.entries.(i) in
  let taken = storage_taken e in
  let accesses = accesses e taken in
  if runs_linear e then s.last_loop <- i;
  let step =
    match member ~known e taken with
    | None -> i
    | Some (device, ranges) ->
        let after = last_conflict s accesses in
        let written =
          List.filter_map
            (fun a -> if a.written then Some a.base else None)
            accesses
        in
        let g =
          match joined s ~device ranges i ~taken ~written ~after with
          | Some g ->
              move s.own ~device i g.first;
              g
          | None ->
              let g = { first = i; calls = [] } in
              Dynarray.add_last (groups_of s device) g;
              g
        in
        g.calls <- e :: g.calls;
        s.group_of.(i) <- Some g;
        List.iter
          (fun b ->
            Tbl.replace s.writers b (inserted g (Tbl.listed s.writers b)))
          written;
        g.first
  in
  List.iter
    (fun a ->
      Tbl.push s.accessed a.base (a, step);
      if a.written then Tbl.push s.writes a.base (a, step);
      if not (Tbl.mem s.first_use a.base) then
        Tbl.replace s.first_use a.base step)
    accesses

(* What runs at the step [i]: an entry apart, or the launch that starts
   there. *)
let launched s i =
  match s.group_of.(i) with
  | None | Some { calls = [ _ ]; _ } -> Some s.entries.(i)
  | Some g when g.first = i -> Some (launch (List.rev g.calls))
  | Some _ -> None

(* [linear] with its launches made, [given] being the storage whose life its
   entries do not decide. *)
let rec group_linear ~known ~in_loop ~given linear =
  let entries = Array.of_list (src linear) in
  let n = Array.length entries in
  (* The buffers a plan may place: a parameter is its caller's. *)
  let buffers e = List.filter (fun b -> op b <> Op.Param) (storage_taken e) in
  let taken = Array.map buffers entries in
  let takers = Tbl.create n in
  Array.iteri (fun i bs -> List.iter (fun b -> Tbl.push takers b i) bs) taken;
  let with_body i e =
    if not (runs_linear e) then e
    else
      (* What other entries take lives through the loop's trips. *)
      let given = Tbl.copy given in
      Tbl.iter
        (fun b at -> if List.exists (( <> ) i) at then Tbl.replace given b ())
        takers;
      let body = group_linear ~known ~in_loop:true ~given (nth e 0) in
      with_first e body
  in
  let entries = Array.mapi with_body entries in
  if n < 2 then replace linear ~src:(Array.to_list entries)
  else begin
    let own = own_storage ~given entries taken takers in
    let s = scan ~in_loop ~given entries own in
    for i = 0 to n - 1 do
      visit ~known s i
    done;
    replace linear ~src:(List.filter_map (launched s) (List.init n Fun.id))
  end

let group ~held linear =
  let given = Tbl.create 16 in
  List.iter (fun b -> Tbl.replace given b ()) held;
  group_linear ~known:(Tbl.create 16) ~in_loop:false ~given linear
