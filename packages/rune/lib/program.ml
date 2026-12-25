(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module D = Nx.Dtype

(* Re-raised with the backtrace of its raise, which a plain [raise] would
   restart at the handler. *)
let reraise e = Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

(* Handlers *)

exception Evaluate

type answer = { answer : 'a. 'a Effect.t -> 'a option }
type failure = (exn * Printexc.raw_backtrace) option ref

let failure () = ref None

(* [Evaluate] asks for a construct's default: no failure. *)
let note (cell : failure) x bt =
  match x with
  | Evaluate -> ()
  | _ -> if Option.is_none !cell then cell := Some (x, bt)

let failed cell x =
  let bt = Printexc.get_raw_backtrace () in
  note cell x bt;
  Printexc.raise_with_backtrace x bt

(* [e]'s answer runs as the runtime asks the handler whether it handles [e],
   outside the function that performed it: what the answer raises is raised
   there, with the backtrace of its raise, so that the function's handlers run
   and its continuation is not dropped. *)
let effc cell { answer } (type a) (e : a Effect.t) :
    ((a, _) Effect.Deep.continuation -> _) option =
  match answer e with
  | None -> None
  | Some r -> Some (fun k -> Effect.Deep.continue k r)
  | exception x ->
      let bt = Printexc.get_raw_backtrace () in
      note cell x bt;
      Some (fun k -> Effect.Deep.discontinue_with_backtrace k x bt)

let handled cell h f x =
  Effect.Deep.match_with f x
    { retc = Fun.id; exnc = reraise; effc = (fun e -> effc cell h e) }

let handle h f x = handled (failure ()) h f x

let transform cell h f x =
  let r = handled cell h f x in
  match !cell with
  | None -> r
  | Some (x, bt) -> Printexc.raise_with_backtrace x bt

type value = V : ('v, 's, 'd) Nx.t -> value
type form = F : ('v, 's, 'd) Nx.Prim.form -> form

let form (V x) = F (Nx.Prim.form x)

(* [v] at [dt] and [set]'s brand. A program binds each variable to a value its
   equation computed at the variable's type, but holds it as a [value], so the
   type is read back from the run-time facts nx checks: the dtype and the set. A
   value is read back at the dtype and set of the form its stand-in was traced
   at, so a failure is a binding at the wrong variable, or a trace at other
   forms than the evaluation's. *)
let cast (type v s d) (dt : (v, s) D.t) (set : d Nx.Devices.t) (V y) :
    (v, s, d) Nx.t =
  match Nx.Prim.coerce dt set y with
  | Some y -> y
  | None when D.equal (Nx.dtype y) dt ->
      invalid_arg
        (Format.asprintf "Rune: a %a value on %a where one on %a was expected"
           Nx.pp_dtype dt Nx.Placement.pp (Nx.placement y) Nx.Placement.pp
           (Nx.Placement.on set))
  | None ->
      invalid_arg
        (Format.asprintf "Rune: a %a value where %a was expected" Nx.pp_dtype
           (Nx.dtype y) Nx.pp_dtype dt)

(* [x] at [f]'s type where it has [f]'s dtype and lies on its set, and [v] at
   [f]'s type, which raises where it does not. *)
let coerce_at (type v s d) (f : (v, s, d) Nx.Prim.form) x :
    (v, s, d) Nx.t option =
  Nx.Prim.coerce f.dtype (Nx.Placement.devices f.placement) x

let cast_at (type v s d) (f : (v, s, d) Nx.Prim.form) v : (v, s, d) Nx.t =
  cast f.dtype (Nx.Placement.devices f.placement) v

(* [v] at [x]'s type. *)
let like x v = cast (Nx.dtype x) (Nx.Placement.devices (Nx.placement x)) v

let returned ~by i y =
  match Nx.Prim.owner y with
  | Some j when j == i -> ()
  | Some _ | None -> (
      match Nx.Prim.refusal ~by y with
      | None -> ()
      | Some message -> invalid_arg message)

(* Whether [a] and [b] are one value. *)
let same (V a) (V b) =
  let set = Nx.Placement.devices (Nx.placement a) in
  match Nx.Prim.coerce (Nx.dtype a) set b with
  | Some b -> a == b
  | None -> false

(* Names *)

(* A map's name is a number no other name has. *)
type axis = int

let axes = Atomic.make 0
let axis () = Atomic.fetch_and_add axes 1
let same_axis = Int.equal

(* A total names no set: its values' set is the one they lie on, which each
   comparison checks. *)
type ('v, 's, 'd) total = { id : ('v * 's) Type.Id.t }

let total () = { id = Type.Id.make () }
let one_total t u = Option.is_some (Type.Id.provably_equal t.id u.id)

let same_total (type v s d w r e) (t : (v, s, d) total) (p : d Nx.Placement.t)
    (u : (w, r, e) total) (q : e Nx.Placement.t) :
    ((v, s, d) Nx.t, (w, r, e) Nx.t) Type.eq option =
  match Type.Id.provably_equal t.id u.id with
  | None -> None
  | Some Type.Equal -> (
      match Nx.Placement.same p q with
      | Some Type.Equal -> Some Type.Equal
      | None -> None)

let total_id t = Type.Id.uid t.id

type 'a probe =
  | Probe : { id : 'a Type.Id.t; tree : ('a, 'd) Nx.Ptree.t } -> 'a probe

let probe tree = Probe { id = Type.Id.make (); tree }
let probe_id (Probe p) = Type.Id.uid p.id
let same_probe (Probe p) (Probe q) = Type.Id.provably_equal p.id q.id

type asked =
  | Asked : 'a probe * bool -> asked
  | Bound_asked : axis * int option -> asked
  | Differentiated_asked : bool -> asked

let sites = Atomic.make 0
let fresh_site () = Atomic.fetch_and_add sites 1

(* Derivations

   A site keeps a program per derivation, keyed by the derivation, the
   abstract values of the derived program's arguments, and the lanes of each
   map the site's program names, which its derived programs' forms depend
   on. *)

type sum_in_map = Shared | Laned | Same

type derivation =
  | Jvp of { tangents : bool array; reverse : bool }
  | Vmap of {
      lanes : bool array;
      sums : sum_in_map array;
      n : int;
      named : bool;
    }
  | Known of { unknown : bool array; donated : bool array }
  | Transpose of { linear : bool array; cts : bool array }
  | Unobserved

(* A form's abstract value: its dtype, shape and placement. *)
let same_abstract (F f) (F g) =
  D.equal f.dtype g.dtype
  && Nx_array.Layout.shape f.layout = Nx_array.Layout.shape g.layout
  && Nx.Placement.equal f.placement g.placement

let same_derivation a b =
  match (a, b) with
  | Jvp a, Jvp b -> a.tangents = b.tangents && a.reverse = b.reverse
  | Vmap a, Vmap b ->
      a.lanes = b.lanes && a.sums = b.sums && a.n = b.n && a.named = b.named
  | Known a, Known b -> a.unknown = b.unknown && a.donated = b.donated
  | Transpose a, Transpose b -> a.linear = b.linear && a.cts = b.cts
  | Unobserved, Unobserved -> true
  | (Jvp _ | Vmap _ | Known _ | Transpose _ | Unobserved), _ -> false

type key = { derivation : derivation; forms : form array; lanes : int list }

module Table = Cache.Make (struct
  type t = key

  let equal a b =
    same_derivation a.derivation b.derivation
    && Array.length a.forms = Array.length b.forms
    && Array.for_all2 same_abstract a.forms b.forms
    && a.lanes = b.lanes

  let hash k =
    let tag =
      match k.derivation with
      | Jvp { tangents; _ } -> Hashtbl.hash (0, tangents)
      | Vmap { lanes; sums; n; _ } -> Hashtbl.hash (1, lanes, sums, n)
      | Known { unknown; donated } -> Hashtbl.hash (2, unknown, donated)
      | Transpose { linear; cts; _ } -> Hashtbl.hash (3, linear, cts)
      | Unobserved -> 4
    in
    Array.fold_left
      (fun h (F f) ->
        (h * 31) + Hashtbl.hash (Nx_array.Layout.shape f.layout))
      tag k.forms
end)

(* Programs *)

type ('v, 's, 'd) Nx.Prim.payload += Var : int -> ('v, 's, 'd) Nx.Prim.payload

type link =
  | Moved : Nx_array.Move.t -> link
  | Bitcast : ('v, 's) Nx.dtype -> link

type addition =
  | Addition :
      ('v, 's, 'd) total * ('v, 's, 'd) Nx.Prim.form * ('v, 's, 'd) Nx.Prim.form
      -> addition

type drops = { starts : int array; vars : int array; last : int array }

type t = {
  owner : Nx.Prim.interpretation;
  params : int array;
  eqns : eqn array;
  outputs : value array;
  adds : addition array;
  slots : int;
  emits : bool;
  mutable drops : drops option; [@atomic]
}

and eqn =
  | Op : { by : string; op : 'r Nx.Prim.t; base : int } -> eqn
  | Do : { c : construct; base : int } -> eqn

and construct =
  | Detach : ('v, 's, 'd) Nx.t -> construct
  | Lanes : axis * ('v, 's, 'd) Nx.t -> construct
  | Lane_index :
      axis * 'd Nx.Placement.t * ('v, 's, 'd) Nx.t option
      -> construct
  | Add : ('v, 's, 'd) total * ('v, 's, 'd) Nx.t -> construct
  | Accumulate : {
      lanes : int;
      running : ('v, 's, 'd) Nx.t;
      x : ('v, 's, 'd) Nx.t;
    }
      -> construct
  | Emit : emission -> construct
  | Callback : callback -> construct
  | Scan : {
      step : t;
      length : int;
      trips : value option;
      reverse : bool;
      stop : stop option;
      init : value array;
      xs : value array;
      captures : value array;
      seeds : value array;
    }
      -> construct
  | Call : {
      body : t;
      args : value array;
      site : site;
      seeds : value array;
    }
      -> construct
  | Custom : {
      name : string;
      primal : t;
      derivative : derivative;
      ny : int;
      args : value array;
      captures : value array;
      residuals : bool;
      applied : bool;
      seeds : value array;
    }
      -> construct
  | Linear : {
      name : string;
      apply : t option;
      transpose : transpose;
      args : value array;
      captures : value array;
      residuals : value array;
      forms : form array;
    }
      -> construct
  | Remat : {
      body : t;
      args : value array;
      seeds : value array;
      differentiated : bool;
    }
      -> construct
  | Switch : switch -> construct
  | Operator : {
      id : int;
      transposed : bool;
      lanes : (int * bool array) list;
      args : value array;
      data : value array;
      forms : form array;
    }
      -> construct
  | Root : {
      name : string;
      system : system;
      solution : value array;
      theta : value array;
      captures : value array;
    }
      -> construct
  | Solve : {
      name : string;
      system : system;
      transposed : bool;
      b : value array;
      data : value array;
      captures : value array;
    }
      -> construct
  | Attention_linear : {
      spec : Attention.spec;
      transposed : bool;
      data : value array;
      args : value array;
    }
      -> construct

and switch = {
  name : string;
  index : value;
  branches : t array;
  captures : value array;
  seeds : value array;
}

and callback = {
  run : value array -> value array;
  lanes : (value array -> value array) option;
  maps : int list;
  args : value array;
  forms : form array;
  paths : string array;
}

and emission =
  | Emission : {
      probe : 'a probe;
      like : 'a;
      site : int;
      lead : int;
      values : value array;
      mask : value option;
    }
      -> emission

and system = {
  id : int;
  operator :
    transposed:bool -> lanes:(int * bool array) list -> t * value array;
  residual : t;
  jacobian : t;
  transpose : name:string -> t;
  solve : t;
}

and derivative = Tangent of t | Pullback of t
and transpose = Traced of t | Host of (value array -> value array)

and stop = {
  name : string;
  flag : int;
  rows : rows option;
  stopped : int option;
}

and rows = Taken | Max

and site = {
  name : string;
  compile : t -> form array -> value array -> value array;
  compiled : (value array -> value array) option;
  axes : axis list;
  customs : bool;
  table : derived Table.t;
}

and derived = {
  program : t;
  at : site;
  flags : bool array;
  linear : (t * site * (int * (string * link) list) option array) option;
}

(* Whether an equation emits, itself or in a program it carries. *)
let rec emitting = function
  | Do { c = Emit _; _ } -> true
  | Do { c; _ } -> List.exists (fun p -> p.emits) (carried_by c)
  | Op _ -> false

(* Whether [eqn] is a callback or carries a program holding one. *)
and calling = function
  | Do { c = Callback _; _ } -> true
  | Do { c; _ } ->
      List.exists (fun p -> Array.exists calling p.eqns) (carried_by c)
  | Op _ -> false

and carried_by = function
  | Scan { step; _ } -> [ step ]
  | Call { body; _ } | Remat { body; _ } -> [ body ]
  | Switch { branches; _ } -> Array.to_list branches
  | Custom { primal; derivative = Tangent d | Pullback d; _ } -> [ primal; d ]
  | Linear { apply; transpose = Traced t; _ } -> Option.to_list apply @ [ t ]
  | Linear { apply; transpose = Host _; _ } -> Option.to_list apply
  | Root { system; _ } | Solve { system; _ } ->
      [ system.residual; system.jacobian; system.solve ]
  | Detach _ | Lanes _ | Lane_index _ | Add _ | Accumulate _ | Emit _
  | Callback _ | Operator _ | Attention_linear _ ->
      []

let operands = function
  | Detach x -> [ V x ]
  | Lanes (_, x) -> [ V x ]
  | Add (_, x) -> [ V x ]
  | Accumulate { running; x; _ } -> [ V running; V x ]
  | Emit (Emission e) -> Array.to_list e.values @ Option.to_list e.mask
  | Lane_index (_, _, x) -> Option.to_list (Option.map (fun x -> V x) x)
  | Callback { args; _ } -> Array.to_list args
  | Scan { trips; init; xs; captures; seeds; _ } ->
      Option.to_list trips
      @ Array.to_list (Array.concat [ init; xs; captures; seeds ])
  | Call { args; seeds; _ } | Remat { args; seeds; _ } ->
      Array.to_list (Array.append args seeds)
  | Custom { args; captures; seeds; _ } ->
      Array.to_list (Array.concat [ args; captures; seeds ])
  | Linear { args; captures; residuals; _ } ->
      Array.to_list (Array.concat [ args; captures; residuals ])
  | Operator { args; data; _ } -> Array.to_list (Array.append args data)
  | Root { solution; theta; captures; _ } ->
      Array.to_list (Array.concat [ solution; theta; captures ])
  | Solve { b; data; captures; _ } ->
      Array.to_list (Array.concat [ b; data; captures ])
  | Attention_linear { data; args; _ } -> Array.to_list (Array.append data args)
  | Switch { index; captures; seeds; _ } ->
      index :: Array.to_list (Array.append captures seeds)

(* For each of [eqns], the variables it reads last, those of [outputs]
   excepted, flat: equation [e]'s are [vars] from [starts.(e)] to
   [starts.(e + 1)], and [last.(v)] is the last reader of variable [v], [-1]
   for one nothing reads. An evaluation drops each value once its last
   reader ran, and one nothing reads once it is made, as the function
   applied eagerly lets each go. *)
let drops owner eqns outputs slots =
  let n = Array.length eqns in
  let last = Array.make slots (-1) and at = ref 0 in
  let mark : 'v 's 'd. int -> ('v, 's, 'd) Nx.t -> unit =
   fun _ x ->
    match Nx.Prim.payload owner x with
    | Some (Var v) -> last.(v) <- !at
    | _ -> ()
  in
  let read (V x) = mark 0 x in
  for e = 0 to n - 1 do
    at := e;
    match eqns.(e) with
    | Op { op; _ } -> Nx.Prim.iteri mark op
    | Do { c; _ } -> List.iter read (operands c)
  done;
  at := n;
  Array.iter read outputs;
  (* The variables sorted by last reader, in order within each, counting
     each equation's into [starts.(e + 1)]. [starts.(e)] then runs as the
     cursor of [e]'s, ending at the start of [e + 1]'s, and moves up one. *)
  let starts = Array.make (n + 1) 0 in
  for v = 0 to slots - 1 do
    let e = last.(v) in
    if e >= 0 && e < n then starts.(e + 1) <- starts.(e + 1) + 1
  done;
  for e = 1 to n do
    starts.(e) <- starts.(e) + starts.(e - 1)
  done;
  let vars = Array.make starts.(n) 0 in
  for v = 0 to slots - 1 do
    let e = last.(v) in
    if e >= 0 && e < n then begin
      vars.(starts.(e)) <- v;
      starts.(e) <- starts.(e) + 1
    end
  done;
  for e = n downto 1 do
    starts.(e) <- starts.(e - 1)
  done;
  starts.(0) <- 0;
  { starts; vars; last }

let make ~owner ~params eqns ~outputs ~adds ~slots =
  let eqns = Array.of_list eqns in
  let emits = Array.exists emitting eqns in
  { owner; params; eqns; outputs; adds; slots; emits; drops = None }

(* [p] with [eqns] and [outputs], which [emits] says whether they emit. *)
let remade ?eqns ?outputs ?emits p =
  let eqns = Option.value eqns ~default:p.eqns
  and outputs = Option.value outputs ~default:p.outputs in
  let emits = Option.value emits ~default:p.emits in
  { p with eqns; outputs; emits; drops = None }

(* [p]'s drops, found at its first evaluation: tracing makes many programs
   that are never evaluated. Two domains may both find them. *)
let dropped p =
  match p.drops with
  | Some d -> d
  | None ->
      let d = drops p.owner p.eqns p.outputs p.slots in
      p.drops <- Some d;
      d

(* A construct travels in a cell, which {!perform} empties once no handler
   answered: [Effect.Unhandled] holds the effect, and the runtime keeps the
   last exception raised reachable while backtraces are recorded, so the
   construct's arguments would outlive the call. *)
type _ Effect.t +=
  | Construct : { mutable c : construct option } -> value array Effect.t

type _ Effect.t += Bound : axis -> int option Effect.t

let bound a =
  match Effect.perform (Bound a) with
  | n -> n
  | exception Effect.Unhandled (Bound _) -> None

type _ Effect.t += Staging : bool Effect.t

let staging () =
  match Effect.perform Staging with
  | b -> b
  | exception Effect.Unhandled Staging -> false

type mode = Forward | Reverse

type rule = {
  name : string;
  mode : mode;
  args : value array;
  rule : value array -> value array * (value array -> value array);
}

(* A rule travels in a cell, emptied once no interpretation answered, as a
   construct does. *)
type _ Effect.t +=
  | Rule : { mutable r : rule option } -> (unit -> value array) option Effect.t

let rule r =
  match Effect.perform (Rule { r = Some r }) with
  | a -> a
  | exception Effect.Unhandled (Rule cell) ->
      cell.r <- None;
      None

(* Sites *)

(* The programs [c] carries. *)
let carried = carried_by

(* The maps [p] names, and those the programs it carries name, in the order
   first named. *)
let named p =
  let found = ref [] in
  let see a = if not (List.mem a !found) then found := !found @ [ a ] in
  let rec go (p : t) =
    Array.iter
      (function
        | Op _ -> ()
        | Do { c; _ } ->
            (match c with
            | Lanes (a, _) | Lane_index (a, _, _) -> see a
            | _ -> ());
            List.iter go (carried c))
      p.eqns
  in
  go p;
  !found

(* Whether [p] or a program it carries holds a construct [pred] holds of. *)
let rec holds pred (p : t) =
  Array.exists
    (function
      | Op _ -> false
      | Do { c; _ } -> pred c || List.exists (holds pred) (carried c))
    p.eqns

let calls = function
  | Callback _ -> true
  | c ->
      List.exists (holds (function Callback _ -> true | _ -> false)) (carried c)

let custom = function Custom _ | Linear _ -> true | _ -> false

(* A site of [body] with the compiling of [s], no compiled form and no derived
   program. *)
let bare s body =
  {
    s with
    compiled = None;
    axes = named body;
    customs = holds custom body;
    table = Table.create ();
  }

let site ~name ~compile p forms =
  let running = Array.map (fun (Addition (_, f, _)) -> F f) p.adds in
  {
    name;
    compile;
    compiled = Some (compile p (Array.append forms running));
    axes = named p;
    customs = holds custom p;
    table = Table.create ();
  }

let axes s = s.axes
let customs s = s.customs
let made = Domain.DLS.new_key (fun () -> ref 0)
let derivations () = !(Domain.DLS.get made)

let derive ?map s derivation forms make =
  let lanes =
    List.map
      (fun a ->
        let n =
          match map with
          | Some (b, n) when same_axis a b -> Some n
          | _ -> bound a
        in
        match n with Some n -> n | None -> -1)
      s.axes
  in
  let key = { derivation; forms; lanes } in
  Table.find s.table key ~miss:ignore (fun () ->
      let (program, pf), flags, linear = make () in
      incr (Domain.DLS.get made);
      let sub (p, forms) = (p, site ~name:s.name ~compile:s.compile p forms) in
      let program, at = sub (program, pf) in
      let linear =
        Option.map
          (fun (l, lf, forwarded) ->
            let l, at = sub (l, lf) in
            (l, at, forwarded))
          linear
      in
      { program; at; flags; linear })

(* Operands *)

type map = { f : 'v 's 'd. ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t }

let map_values m = Array.map (fun (V x) -> V (m.f x))

type _ Effect.t += Keeping : map option Effect.t

let keeping () =
  match Effect.perform Keeping with
  | m -> m
  | exception Effect.Unhandled Keeping -> None

let map_operands m = function
  | Detach x -> Detach (m.f x)
  | Lanes (a, x) -> Lanes (a, m.f x)
  | Lane_index (a, p, x) -> Lane_index (a, p, Option.map m.f x)
  | Add (t, x) -> Add (t, m.f x)
  | Accumulate { lanes; running; x } ->
      Accumulate { lanes; running = m.f running; x = m.f x }
  | Callback c -> Callback { c with args = map_values m c.args }
  | Emit (Emission e) ->
      let mask = Option.map (fun (V x) -> V (m.f x)) e.mask in
      Emit (Emission { e with values = map_values m e.values; mask })
  | Scan s ->
      Scan
        {
          s with
          trips = Option.map (fun (V x) -> V (m.f x)) s.trips;
          init = map_values m s.init;
          xs = map_values m s.xs;
          captures = map_values m s.captures;
          seeds = map_values m s.seeds;
        }
  | Call c ->
      Call { c with args = map_values m c.args; seeds = map_values m c.seeds }
  | Custom c ->
      Custom
        {
          c with
          args = map_values m c.args;
          captures = map_values m c.captures;
          seeds = map_values m c.seeds;
        }
  | Linear c ->
      Linear
        {
          c with
          args = map_values m c.args;
          captures = map_values m c.captures;
          residuals = map_values m c.residuals;
        }
  | Remat r ->
      Remat { r with args = map_values m r.args; seeds = map_values m r.seeds }
  | Operator o ->
      Operator { o with args = map_values m o.args; data = map_values m o.data }
  | Root r ->
      Root
        {
          r with
          solution = map_values m r.solution;
          theta = map_values m r.theta;
          captures = map_values m r.captures;
        }
  | Solve s ->
      Solve
        {
          s with
          b = map_values m s.b;
          data = map_values m s.data;
          captures = map_values m s.captures;
        }
  | Attention_linear a ->
      Attention_linear
        { a with data = map_values m a.data; args = map_values m a.args }
  | Switch s ->
      Switch
        {
          s with
          index =
            (let (V i) = s.index in
             V (m.f i));
          captures = map_values m s.captures;
          seeds = map_values m s.seeds;
        }

let construct_name = function
  | Scan { stop = None; _ } -> "a scan"
  | Scan { stop = Some _; _ } -> "an iterate"
  | Lanes _ -> "Rune.lanes"
  | Lane_index _ -> "Rune.lane_index"
  | Call _ -> "a call"
  | Remat _ -> "Rune.remat"
  | Operator _ -> "Rune.root's operator"
  | Root { name; _ } -> name
  | Solve { name; _ } -> name ^ "'s linear solve"
  | Attention_linear _ -> "Nx.attention's derivative"
  | Switch { name; _ } -> name
  | Add _ -> "an addition"
  | Accumulate _ -> "Rune.Total.add"
  | Emit _ -> "an emission"
  | Detach _ -> "Rune.detach"
  | Callback _ -> "Rune.callback"
  | Custom { name; _ } | Linear { name; _ } -> name

let once f =
  let cell = ref None and lock = Mutex.create () in
  fun ~name ->
    Mutex.protect lock (fun () ->
        match !cell with
        | Some p -> p
        | None ->
            let p = f ~name in
            cell := Some p;
            p)

(* A system's programs at its construct's level; the operator's, a lane's,
   stay. *)
let map_system f s =
  {
    s with
    residual = f s.residual;
    jacobian = f s.jacobian;
    transpose = once (fun ~name -> f (s.transpose ~name));
    solve = f s.solve;
  }

let map_programs f c =
  let mapped =
    match c with
    | Detach _ | Lanes _ | Lane_index _ | Add _ | Accumulate _ | Emit _
    | Callback _ | Operator _ | Attention_linear _ ->
        c
    | Scan s -> Scan { s with step = f s.step }
    | Call k ->
        let body = f k.body in
        if body == k.body then c
        else Call { k with body; site = bare k.site body }
    | Custom k ->
        let derivative =
          match k.derivative with
          | Tangent t -> Tangent (f t)
          | Pullback p -> Pullback (f p)
        in
        Custom { k with primal = f k.primal; derivative }
    | Linear k ->
        let transpose =
          match k.transpose with Traced t -> Traced (f t) | Host _ as h -> h
        in
        Linear { k with apply = Option.map f k.apply; transpose }
    | Remat r -> Remat { r with body = f r.body }
    | Root r -> Root { r with system = map_system f r.system }
    | Solve s -> Solve { s with system = map_system f s.system }
    | Switch s -> Switch { s with branches = Array.map f s.branches }
  in
  if List.for_all2 ( == ) (carried mapped) (carried c) then c else mapped

(* Forms *)

(* Outputs [i] to [j - 1]. *)
let slice a i j = Array.sub a i (j - i)
let contiguous shape = Nx_array.Layout.contiguous (Iarray.of_array shape)

let shape_of (f : _ Nx.Prim.form) =
  Iarray.to_array (Nx_array.Layout.shape f.layout)

(* The form of a value of [f]'s with a leading axis of [n]. *)
let stacked n (F f) =
  F
    {
      f with
      layout = contiguous (Array.append [| n |] (shape_of f));
      placement = Nx.Placement.with_leading_axis f.placement;
    }

(* The running totals out [p]'s outputs end with. *)
let tail p =
  let n = Array.length p.outputs in
  slice p.outputs (n - Array.length p.adds) n

(* A loop's sums: one per total and shape its programs add to, in the order
   their programs first take them, each the chain of that total's additions in
   the order they are made, as an eager loop would make them. With each
   program's totals, the sum each feeds. *)
let sums programs =
  let found = ref [] in
  (* A sum's addition and form are its first addition's. *)
  let index (Addition (t, _, out) as a) =
    let f = { out with layout = contiguous (shape_of out) } in
    let shape = shape_of f in
    let rec go k = function
      | [] ->
          found := !found @ [ (a, F f) ];
          k
      | (Addition (u, _, _), F g) :: rest ->
          if
            one_total t u
            && Option.is_some (Nx.Placement.same out.placement g.placement)
            && shape_of g = shape
          then k
          else go (k + 1) rest
    in
    go 0 !found
  in
  let feeds = List.map (fun p -> Array.map index p.adds) programs in
  let adds, forms = List.split !found in
  (Array.of_list adds, Array.of_list forms, feeds)

let feeds step =
  match sums [ step ] with
  | adds, forms, [ feeds ] -> (adds, forms, feeds)
  | _ -> invalid_arg "Rune: a step's sums"

(* The additions a construct's results end with: its sums, one per total and
   shape its programs thread, which it starts from its seeds; then for a custom
   rule its tangent map's running totals out, chains from the identity. *)
let additions = function
  | Detach _ | Lanes _ | Lane_index _ | Add _ | Accumulate _ | Emit _
  | Callback _ | Operator _ | Root _ | Solve _ | Attention_linear _ ->
      [||]
  | Scan { step = p; _ } | Call { body = p; _ } | Remat { body = p; _ } ->
      let adds, _, _ = sums [ p ] in
      adds
  | Switch { branches; _ } ->
      let adds, _, _ = sums (Array.to_list branches) in
      adds
  | Custom { primal; derivative = Tangent t; _ } ->
      let adds, _, _ = sums [ primal ] in
      Array.append adds t.adds
  | Custom { primal; derivative = Pullback _; _ } ->
      let adds, _, _ = sums [ primal ] in
      adds
  | Linear { apply = Some a; _ } -> a.adds
  | Linear { apply = None; _ } -> [||]

(* How many of a construct's additions it starts from its seeds. *)
let seeded_count = function
  | Custom { primal; _ } ->
      let adds, _, _ = sums [ primal ] in
      Array.length adds
  | Linear _ -> 0
  | c -> Array.length (additions c)

(* [c] starting its sums from [seeds]. *)
let with_seeds c seeds =
  match c with
  | Scan s -> Scan { s with seeds }
  | Call s -> Call { s with seeds }
  | Remat s -> Remat { s with seeds }
  | Switch s -> Switch { s with seeds }
  | Custom s -> Custom { s with seeds }
  | c -> c

let no_map name =
  invalid_arg (name ^ ": no map named by the axis is around the call")

let rec forms = function
  | Detach x -> [| form (V x) |]
  | Emit _ -> [||]
  | Lanes (a, x) -> (
      match bound a with
      | Some n -> [| stacked n (form (V x)) |]
      | None -> no_map "Rune.lanes")
  | Lane_index (_, placement, _) ->
      [| F { dtype = Nx.int32; layout = contiguous [||]; placement } |]
  | Add _ -> [||]
  | Accumulate { running; _ } -> [| form (V running) |]
  | Callback { forms; _ } -> forms
  | Scan { step; length; trips; stop; init; _ } ->
      let nc = Array.length init and no = Array.length step.outputs in
      let na = Array.length step.adds in
      (* The carry lies where the step returns it, unless no row may run. *)
      let carry =
        if length = 0 || Option.is_some trips || Option.is_some stop then
          Array.map form init
        else Array.map form (slice step.outputs 0 nc)
      in
      let count =
        match stop with
        | Some { name; rows = Some Taken; _ } ->
            invalid_arg
              (name ^ ": an iterate stacking the steps it takes has no form")
        | Some { flag; rows = Some Max; _ } ->
            (* The count lies where the stop does, where a map whose lanes stop
               apart counts each lane's steps. *)
            let (F u) = form init.(flag) in
            [|
              F
                {
                  dtype = Nx.int32;
                  layout = contiguous [||];
                  placement = Nx.Placement.(closed (uncut u.placement));
                };
            |]
        | Some { rows = None; _ } | None -> [||]
      in
      let ys = Array.map form (slice step.outputs nc (no - na)) in
      let _, sums, _ = sums [ step ] in
      Array.concat [ carry; count; Array.map (stacked length) ys; sums ]
  | Call { body = p; _ } | Remat { body = p; _ } -> results p
  | Custom { primal; derivative = Tangent t; _ } ->
      Array.append (results primal) (Array.map form (tail t))
  | Custom { primal; derivative = Pullback _; _ } -> results primal
  | Linear { apply = Some a; forms; _ } ->
      Array.append forms (Array.map form (tail a))
  | Linear { apply = None; forms; _ } -> forms
  | Operator { forms; _ } -> forms
  | Root { solution; _ } -> Array.map form solution
  | Solve { system; b; _ } ->
      Array.map form (slice system.solve.outputs 0 (Array.length b))
  | Attention_linear { transposed = false; data; _ } ->
      let n = Array.length data in
      [| form data.(n - 2); form data.(n - 1) |]
  | Attention_linear { spec; transposed = true; data; _ } ->
      (* The loads follow the query, keys, values, table, rows, lengths and
         starts. *)
      let first =
        3 + Bool.to_int spec.paged + Bool.to_int spec.rows
        + Bool.to_int spec.lengths + Bool.to_int spec.starts
      in
      let loads = Array.sub data first (Array.length spec.tangents) in
      let qkv = List.filteri (fun j _ -> spec.tracked.(j)) [ 0; 1; 2 ] in
      Array.append
        (Array.of_list (List.map (fun j -> form data.(j)) qkv))
        (Array.of_list
           (List.filteri (fun j _ -> spec.tangents.(j)) (Array.to_list (Array.map form loads))))
  | Switch { branches; _ } ->
      let _, sums, _ = sums (Array.to_list branches) in
      Array.append (switched branches) sums

(* A switch's results' forms, its first branch's: every branch's agree. *)
and switched branches =
  let p = branches.(0) in
  Array.map form
    (slice p.outputs 0 (Array.length p.outputs - Array.length p.adds))

(* The forms of [p]'s results, then its sums'. *)
and results p =
  let n = Array.length p.outputs - Array.length p.adds in
  let _, sums, _ = sums [ p ] in
  Array.append (Array.map form (slice p.outputs 0 n)) sums

(* Values of a form *)

let filled ~zero (F f) =
  let v = if zero then D.zero f.dtype else Nx_kernel.neutral Add f.dtype in
  V (Nx.full_at f.placement f.dtype (shape_of f) v)

let add (V a) b = V (Nx.add a (like a b))

(* Rows each read at [f], the form their output was traced at. *)
let stack (F f) vs =
  let set = Nx.Placement.devices f.placement in
  V (Nx.stack ~axis:0 (List.map (cast f.dtype set) vs))

(* Running totals *)

type _ Effect.t +=
  | Running :
      ('v, 's, 'd) total * ('v, 's, 'd) Nx.Prim.form
      -> ('v, 's, 'd) Nx.t option Effect.t
  | Replace :
      ('v, 's, 'd) total * ('v, 's, 'd) Nx.Prim.form * ('v, 's, 'd) Nx.t
      -> unit Effect.t

let running t f =
  match Effect.perform (Running (t, f)) with
  | r -> r
  | exception Effect.Unhandled (Running _) -> None

let replace t f x = Effect.perform (Replace (t, f, x))

(* Probes *)

type _ Effect.t += Open : 'a probe -> bool Effect.t
type _ Effect.t += Within : bool Effect.t
type _ Effect.t += Differentiated : bool Effect.t

let within () =
  match Effect.perform Within with
  | b -> b
  | exception Effect.Unhandled Within -> false

let differentiated () =
  match Effect.perform Differentiated with
  | b -> b
  | exception Effect.Unhandled Differentiated -> false

let opened p =
  match Effect.perform (Open p) with
  | b -> b
  | exception Effect.Unhandled (Open _) -> false

(* [p] without its emissions, nor those of the programs it carries. *)
let rec unobserved p =
  if not p.emits then p
  else
    let keep = function Do { c = Emit _; _ } -> false | _ -> true in
    let eqn = function Do { c; base } -> Do { c = quiet c; base } | e -> e in
    let eqns =
      Array.map eqn (Array.of_list (List.filter keep (Array.to_list p.eqns)))
    in
    remade ~eqns ~emits:false p

(* [c] with the programs it carries {!unobserved}. A call's is derived at its
   site, so that it compiles once. *)
and quiet = function
  | Call c when c.body.emits ->
      let forms = Array.map form c.args in
      let d =
        derive c.site Unobserved forms (fun () ->
            ((unobserved c.body, forms), [||], None))
      in
      Call { c with body = d.program; site = d.at }
  | c -> map_programs unobserved c

type 'd where = Nowhere | At of 'd Nx.Placement.t option

type _ Effect.t +=
  | Where : ('v, 's, 'd) total * 'd Nx.Placement.t -> 'd where Effect.t

let where t p =
  match Effect.perform (Where (t, p)) with
  | w -> w
  | exception Effect.Unhandled (Where _) -> Nowhere

type _ Effect.t +=
  | Accepts : ('v, 's, 'd) total * ('v, 's, 'd) Nx.Prim.form -> unit Effect.t

let accepts t f =
  match Effect.perform (Accepts (t, f)) with
  | () -> ()
  | exception Effect.Unhandled (Accepts _) -> ()

(* What answers for a running value takes any addition to it; otherwise the
   addition reaches a collect, which may refuse it. *)
let admits t f = if Option.is_none (running t f) then accepts t f

(* Evaluation *)

(* An unbound slot. *)
let hole = V (Nx.zeros Nx.bool [||] : (bool, Nx.bool_elt, Nx.host) Nx.t)

(* Whether [until]'s output, a boolean of one element at any set, holds. *)
let stops (V y) =
  match D.equal_witness (Nx.dtype y) Nx.bool with
  | Some Type.Equal -> (Nx.item (List.init (Nx.ndim y) (fun _ -> 0)) y : bool)
  | None ->
      invalid_arg
        (Format.asprintf "Rune: until gave a %a value, not a boolean"
           Nx.pp_dtype (Nx.dtype y))

(* A running value computed on a set its total's running value does not lie
   on. *)
let unset (V y) =
  invalid_arg
    (Format.asprintf
       "Rune.Total.add: a running total takes a value on %a, as the lanes of a \
        map held apart compute it, which its running value's set cannot hold; \
        give the collect's init that placement"
       Nx.Placement.pp (Nx.placement y))

(* Callbacks *)

let refused what =
  Invalid_argument
    ("Rune.callback: the function " ^ what ^ " collected around the call")

(* [f ()] outside every transformation and tracer around it, where an addition
   or an emission that would reach a collect around the call raises and one
   that would reach none is dropped, and a draw without a key raises. A collect
   inside [f] is [f]'s own: it answers first. *)
let guarded f =
  let answer (type a) (e : a Effect.t) : a option =
    match e with
    | Accepts (t, f) -> (
        match where t f.placement with
        | Nowhere -> Some ()
        | At _ -> raise (refused "adds to a total"))
    | Running _ -> Some None
    | Construct { c = Some (Add _ | Emit _) } -> Some [||]
    | Within -> Some false
    | Differentiated -> Some false
    | Staging -> Some false
    | Keeping -> Some None
    | Bound _ -> Some None
    | Rule _ -> Some None
    | Open p ->
        if opened p then raise (refused "emits to a probe") else Some false
    | _ -> None
  in
  Nx.Rng.refusing "Rune.callback" (fun () -> handle { answer } f ())

(* [ys] of the forms [c] declares, or the first path where they differ. *)
let conform c ys =
  let fail fmt = Format.kasprintf invalid_arg ("Rune.callback: " ^^ fmt) in
  if Array.length ys <> Array.length c.forms then
    fail "%d results, where like has %d" (Array.length ys)
      (Array.length c.forms);
  Array.iteri
    (fun k (V y) ->
      let (F f) = c.forms.(k) in
      let path = c.paths.(k) in
      let shape = Iarray.to_array (Nx_array.Layout.shape f.layout) in
      if not (D.equal (Nx.dtype y) f.dtype) then
        fail "%s: dtype %a, where like has %a" path Nx.pp_dtype (Nx.dtype y)
          Nx.pp_dtype f.dtype
      else if Nx.shape y <> shape then
        fail "%s: shape %a, where like has %a" path Nx.pp_shape (Nx.shape y)
          Nx.pp_shape shape
      else if not (Nx.Placement.equal (Nx.placement y) f.placement) then
        fail "%s: placement %a, where like has %a" path Nx.Placement.pp
          (Nx.placement y) Nx.Placement.pp f.placement)
    ys

(* [c]'s results: its function's on its arguments, or under the maps that
   batch it through [~lanes], that function's on every lane, the maps' axes
   merged into one, outer lanes major. *)
let called c =
  let ys =
    guarded @@ fun () ->
    match (c.lanes, c.maps) with
    | Some g, (_ :: _ as maps) ->
        let k = List.length maps and n = List.fold_left ( * ) 1 maps in
        let rest s j = Array.sub s j (Array.length s - j) in
        let merge (V x) =
          V (Nx.reshape (Array.append [| n |] (rest (Nx.shape x) k)) x)
        in
        (* A result without the lanes' axis is left for [conform]. *)
        let split (V y) =
          let s = Nx.shape y in
          if Array.length s = 0 || s.(0) <> n then V y
          else V (Nx.reshape (Array.append (Array.of_list maps) (rest s 1)) y)
        in
        Array.map split (g (Array.map merge c.args))
    | _ -> c.run c.args
  in
  conform c ys;
  ys

(* In [env], the values the equation [e] made from [base] to [stop] that
   nothing reads, then those [e] read last. *)
let drop d env e base stop =
  for v = base to stop - 1 do
    if d.last.(v) < 0 then env.(v) <- hole
  done;
  for k = d.starts.(e) to d.starts.(e + 1) - 1 do
    env.(d.vars.(k)) <- hole
  done

let moves : type r. r Nx.Prim.t -> bool = function
  | Nx.Prim.Move _ -> true
  | _ -> false

(* The evaluation of [p]'s equations over [env] that owns the memory of
   each argument [donated] marks and of each value an operation makes,
   and gives each to the operation that reads it last as a donation,
   where that operation reads it once: nx may write that operation's
   result over it, with the same bits. It owns the values its operations
   make only in a program of operations alone, since a construct may keep
   or give back what it reads; a value that two slots hold, as an
   operation that gives an operand back makes, and one a construct reads
   are owned by none, and a movement, which passes a donation on as a
   handle for its readers to consume, receives none, so that no donation
   kills what another reads. *)
let owning p d env donated ~lookup ~perform =
  let owner = p.owner in
  let plain = Array.for_all (function Op _ -> true | Do _ -> false) p.eqns in
  let owned = Bytes.make p.slots '\000' in
  let mark k b = if b then Bytes.set owned p.params.(k) '\001' in
  Array.iteri mark donated;
  let given = Bytes.make p.slots '\000' in
  let slots_of op =
    let ns = ref [] in
    let see : 'v 's 'd. int -> ('v, 's, 'd) Nx.t -> unit =
     fun _ x ->
      match Nx.Prim.payload owner x with
      | Some (Var n) -> ns := n :: !ns
      | _ -> ()
    in
    Nx.Prim.iteri see op;
    !ns
  in
  (* Marks the slots of [ns] that [e] reads last, once each, given. *)
  let giving e ns ~on =
    for k = d.starts.(e) to d.starts.(e + 1) - 1 do
      let n = d.vars.(k) in
      let once = List.length (List.filter (( = ) n) ns) = 1 in
      if Bytes.get owned n = '\001' && once then
        Bytes.set given n (if on then '\001' else '\000')
    done
  in
  let lookup_op (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t =
    match Nx.Prim.payload owner x with
    | Some (Var n) when Bytes.get given n = '\001' ->
        Nx.donate (like x env.(n))
    | _ -> lookup.f x
  in
  (* Marks the values an operation made from [base] to [stop] owned, but
     one that is the value of one of its operands' slots [ns], which then
     is disowned too: nx gives an operand back as it is. *)
  let own ns base stop =
    for v = base to stop - 1 do
      let (V y) = env.(v) in
      let aliased = ref false in
      List.iter
        (fun n ->
          let (V x) = env.(n) in
          if Obj.repr x == Obj.repr y then begin
            Bytes.set owned n '\000';
            aliased := true
          end)
        ns;
      if not !aliased then Bytes.set owned v '\001'
    done
  in
  (* A construct may keep its operands, as an addition to a total does, so
     it disowns them. *)
  let disown c =
    List.iter
      (fun (V x) ->
        match Nx.Prim.payload owner x with
        | Some (Var n) -> Bytes.set owned n '\000'
        | _ -> ())
      (operands c)
  in
  let at = ref 0 in
  let bind (type v s d) (y : (v, s, d) Nx.t) =
    env.(!at) <- V y;
    incr at
  in
  Array.iteri
    (fun e eqn ->
      match eqn with
      | Op { by; op; base } ->
          let ns = slots_of op in
          let donating = not (moves op) in
          if donating then giving e ns ~on:true;
          let op' = Nx.Prim.map lookup_op op in
          if donating then giving e ns ~on:false;
          let r = Nx.Prim.eval ~by op' in
          at := base;
          Nx.Prim.iter_results bind op' r;
          if donating && plain then own ns base !at;
          drop d env e base !at
      | Do { c; base } ->
          disown c;
          let r = perform c in
          Array.blit r 0 env base (Array.length r);
          drop d env e base (base + Array.length r))
    p.eqns

let rec eval ?totals ?donated p args =
  let na = Array.length p.adds in
  let totals =
    match totals with
    | Some ts -> ts
    | None ->
        Array.map (fun (Addition (_, f, _)) -> filled ~zero:false (F f)) p.adds
  in
  let args = Array.append args totals in
  if Array.length args <> Array.length p.params || Array.length totals <> na
  then
    invalid_arg
      (Printf.sprintf "Rune: a program of %d parameters applied to %d values"
         (Array.length p.params) (Array.length args));
  let env = Array.make p.slots hole in
  Array.iteri (fun k slot -> env.(slot) <- args.(k)) p.params;
  let owner = p.owner in
  let lookup (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t =
    match Nx.Prim.payload owner x with Some (Var n) -> like x env.(n) | _ -> x
  in
  let m = { f = lookup } in
  let at = ref 0 in
  let bind (type v s d) (y : (v, s, d) Nx.t) =
    env.(!at) <- V y;
    incr at
  in
  let d = dropped p in
  (match donated with
  | Some donated ->
      let perform c = perform (map_operands m c) in
      owning p d env donated ~lookup:m ~perform
  | None ->
      Array.iteri
        (fun e eqn ->
          match eqn with
          | Op { by; op; base } ->
              let op = Nx.Prim.map lookup op in
              let r = Nx.Prim.eval ~by op in
              at := base;
              Nx.Prim.iter_results bind op r;
              drop d env e base !at
          | Do { c; base } ->
              let r = perform (map_operands m c) in
              Array.blit r 0 env base (Array.length r);
              drop d env e base (base + Array.length r))
        p.eqns);
  map_values m p.outputs

and perform c =
  let unanswered = function Some c' -> c' == c | None -> false in
  match Effect.perform (Construct { c = Some c }) with
  | r -> r
  | exception Effect.Unhandled (Construct cell) when unanswered cell.c ->
      cell.c <- None;
      fallback c
  | exception Evaluate -> fallback c

(* A construct whose programs emit gathers each site's rows as its default runs,
   and offers them once per site when it returns or raises. *)
and fallback c =
  if List.exists (fun p -> p.emits) (carried c) then
    gathering (fun () -> default c)
  else default c

and gathering : 'a. ?lanes:bool -> (unit -> 'a) -> 'a =
 fun ?(lanes = false) f ->
  let sites = ref [] in
  let keep (Emission e as em) =
    match List.assoc_opt e.site !sites with
    | Some rows -> rows := em :: !rows
    | None -> sites := (e.site, ref [ em ]) :: !sites
  in
  (* The sites in the order their emits were traced. *)
  let flush () =
    List.iter
      (fun (_, rows) ->
        let em = merge (List.rev !rows) in
        ignore (perform (Emit (if lanes then unlaned em else em))))
      (List.sort (fun (a, _) (b, _) -> Int.compare a b) !sites)
  in
  let answer (type a) (e : a Effect.t) : a option =
    match e with
    | Construct { c = Some (Emit em) } ->
        keep em;
        Some [||]
    | _ -> None
  in
  match handle { answer } f () with
  | r ->
      flush ();
      r
  | exception x ->
      let bt = Printexc.get_raw_backtrace () in
      flush ();
      Printexc.raise_with_backtrace x bt

(* One site's rows, in order, as one emission: its arrays concatenated along the
   axis after its lanes, and their masks where one has a mask. *)
and merge = function
  | [ em ] -> em
  | Emission e :: _ as ems ->
      let cat (V x) vs =
        V (Nx.concatenate ~axis:e.lead (List.map (like x) vs))
      in
      let values =
        Array.mapi
          (fun j v -> cat v (List.map (fun (Emission f) -> f.values.(j)) ems))
          e.values
      in
      let masked = List.filter_map (fun (Emission f) -> f.mask) ems in
      let mask =
        match masked with
        | [] -> None
        | m :: _ -> Some (cat m (List.map (rows_mask m) ems))
      in
      Emission { e with values; mask }
  | [] -> invalid_arg "Rune: a site of no rows"

(* [em]'s mask, or one that holds for each of its rows, at [m]'s set. *)
and rows_mask (V m) (Emission f) =
  match (f.mask, f.values) with
  | Some v, _ -> v
  | None, [||] -> V m
  | None, vs ->
      let (V x) = vs.(0) in
      let shape = Array.sub (Nx.shape x) 0 (f.lead + 1) in
      let at = Nx.beside m in
      V (Nx.ones_at at (Nx.dtype m) shape)

(* A map's emission, its lanes the first axis, with its lanes merged into the
   next one: lane-major. *)
and unlaned (Emission e) =
  if e.lead < 1 then invalid_arg "Rune: an emission without its map's lanes";
  let merged (V x) =
    let s = Nx.shape x in
    let rest = Array.sub s 2 (Array.length s - 2) in
    V (Nx.reshape (Array.append [| s.(0) * s.(1) |] rest) x)
  in
  let values = Array.map merged e.values in
  Emission { e with lead = e.lead - 1; values; mask = Option.map merged e.mask }

and default = function
  | Detach x -> [| V x |]
  | Lanes _ -> no_map "Rune.lanes"
  | Lane_index _ -> no_map "Rune.lane_index"
  | Add _ | Emit _ -> [||]
  | Accumulate { lanes; running; x } -> [| V (added ~lanes running x) |]
  | Callback c -> called c
  | Scan { step; length; trips; reverse; stop; init; xs; captures; seeds } ->
      scan step ~length ~trips ~reverse ~stop ~init ~xs ~captures ~seeds
  | Call { body; args; site; seeds } ->
      let untraced (V x) = Option.is_none (Nx.Prim.owner x) in
      from_seeds body seeds (fun totals ->
          match site.compiled with
          | Some run
            when Array.for_all untraced args
                 && Array.for_all untraced totals
                 && not (staging ()) ->
              run (Array.append args totals)
          | _ -> eval ~totals body args)
  | Custom { primal; derivative; ny; args; captures; residuals; seeds; _ } ->
      let args = Array.append args captures in
      let nr = Array.length primal.outputs - ny - Array.length primal.adds in
      (* A tangent map's additions, which no differentiation made. *)
      let tadds =
        match derivative with
        | Tangent t -> Array.map (fun v -> filled ~zero:false (form v)) (tail t)
        | Pullback _ -> [||]
      in
      if residuals then
        Array.append
          (from_seeds primal seeds (fun totals -> eval ~totals primal args))
          tadds
      else
        let p = values_only primal ~ny in
        let out = from_seeds p seeds (fun totals -> eval ~totals p args) in
        Array.concat
          [
            slice out 0 ny;
            Array.make nr hole;
            slice out ny (Array.length out);
            tadds;
          ]
  | Linear { apply = Some a; args; captures; _ } ->
      eval a (Array.append args captures)
  | Linear { name; apply = None; _ } ->
      invalid_arg
        (name
       ^ ": a custom_vjp rule has no forward derivative; give the function a \
          custom_jvp rule")
  | Remat { body; args; seeds; _ } ->
      from_seeds body seeds (fun totals -> eval ~totals body args)
  | Switch { name; index; branches; captures; seeds } ->
      let n = Array.length branches in
      let k = count index in
      if k < 0 || k >= n then
        invalid_arg
          (Printf.sprintf "%s: index %d outside 0 .. %d" name k (n - 1));
      let _, forms, feeds = sums (Array.to_list branches) in
      let acc = accumulators forms seeds in
      let p = branches.(k) in
      let out = evaluate p (List.nth feeds k) acc captures in
      let results = slice out 0 (Array.length out - Array.length p.adds) in
      Array.append results acc
  | Operator _ ->
      invalid_arg
        "Rune.root: linear_solve's operator was applied after linear_solve \
         returned"
  | Root { solution; _ } -> solution
  | Solve { system; transposed; b; data; captures; _ } ->
      let p = solving system ~transposed in
      slice (eval p (Array.concat [ b; data; captures ])) 0 (Array.length b)
  | Attention_linear { spec; transposed; data; args } ->
      attention_linear spec ~transposed data args

and attention_linear spec ~transposed data args =
  let (V q) = data.(0) in
  let set = Nx.Placement.devices (Nx.placement q) in
  let any (V x) =
    match Nx.Prim.coerce (Nx.dtype x) set x with
    | Some y -> Nx.Prim.Any y
    | None -> invalid_arg "Nx.attention's derivative: operands of two sets"
  in
  Attention.linear spec ~transposed ~read:(not (staging ()))
    (Array.map any data) (Array.map any args)
  |> Array.map (fun (Nx.Prim.Any y) -> V y)

(* [p] with the operator [id]'s applications calls of [body]'s programs, [p]
   itself where it applies none. *)
and fill (p : t) ~id body =
  let eqn = function
    | Do { c = Operator o; base } when o.id = id ->
        let body, captures = body ~transposed:o.transposed ~lanes:o.lanes in
        let args = Array.concat [ o.args; o.data; captures ] in
        let site = evaluated ~name:"Rune.root" body in
        Do { c = Call { body; args; site; seeds = [||] }; base }
    | Do { c; base } as e ->
        let c' = map_programs (fun q -> fill q ~id body) c in
        if c' == c then e else Do { c = c'; base }
    | Op _ as e -> e
  in
  let eqns = Array.map eqn p.eqns in
  if Array.for_all2 ( == ) eqns p.eqns then p
  else remade ~eqns ~emits:(Array.exists emitting eqns) p

and solving system ~transposed =
  fill system.solve ~id:system.id (fun ~transposed:t ~lanes ->
      system.operator ~transposed:(t <> transposed) ~lanes)

(* The programs evaluating [c] runs: a linear construct's transpose and a custom
   rule's derivative run only in a backward pass, and the evaluation of a root
   reads its solution alone. *)
and programs_run = function
  | Linear { apply; _ } -> Option.to_list apply
  | Custom { primal; _ } -> [ primal ]
  | Root _ -> []
  | Solve { system; transposed; _ } -> [ solving system ~transposed ]
  | c -> carried c

(* Whether a run of [eq] checks: by a [Check], or by a stopped scan's [length]
   or a switch's index, which the run's check holds too. *)
and checking = function
  | Op { op = Nx.Prim.Check _; _ } -> true
  | Op _ -> false
  | Do { c = Scan { stop = Some _; _ } | Switch _; _ } -> true
  | Do { c; _ } -> List.exists checks (programs_run c)

and checks (p : t) = Array.exists checking p.eqns

(* A site of [body] that evaluates it, as each program derived from it. *)
and evaluated ~name body =
  let compile p _ vs =
    let n = Array.length vs - Array.length p.adds in
    eval ~totals:(slice vs n (Array.length vs)) p (slice vs 0 n)
  in
  {
    name;
    compile;
    compiled = None;
    axes = named body;
    customs = holds custom body;
    table = Table.create ();
  }

and eval_seeded p ~seeds args =
  from_seeds p seeds (fun totals -> eval ~totals p args)

(* [f totals], [p]'s outputs from its totals' running values in [totals], its
   sums started from [seeds] and ended where its running values out are. *)
and from_seeds p seeds f =
  let _, forms, feeds = sums [ p ] in
  let feeds = List.hd feeds and acc = accumulators forms seeds in
  let out = feeding p feeds acc f in
  Array.append (slice out 0 (Array.length out - Array.length feeds)) acc

(* [f totals], [p]'s outputs from its running totals in [totals], each taken
   from the innermost collect or tracer that answers for its total and handed
   back its running value out, the results alone. A total none answers for, or
   whose running value [p] cannot take, starts from the identity, and its end is
   added to it. *)
and threaded ?lanes p f =
  threading ?lanes p.adds (fun totals ->
      let out = f totals in
      let n = Array.length out - Array.length p.adds in
      (slice out n (Array.length out), slice out 0 n))

and threading :
    'a.
    ?lanes:int * bool array ->
    addition array ->
    (value array -> value array * 'a) ->
    'a =
 fun ?lanes adds f ->
  let laned_form (type v s d) n (f : (v, s, d) Nx.Prim.form) :
      (v, s, d) Nx.Prim.form =
    {
      f with
      layout = contiguous (Array.append [| n |] (shape_of f));
      placement = Nx.Placement.with_leading_axis f.placement;
    }
  in
  let at (type v s d) k (f : (v, s, d) Nx.Prim.form) : (v, s, d) Nx.Prim.form =
    match lanes with Some (n, laned) when laned.(k) -> laned_form n f | _ -> f
  in
  (* A running value out holds the lanes its value does: those of its running
     value in, or those an addition gave it, one more axis than it has. *)
  let at_out (type v s d) k (f : (v, s, d) Nx.Prim.form) shape :
      (v, s, d) Nx.Prim.form =
    match lanes with
    | Some (n, laned) when laned.(k) -> laned_form n f
    | Some (n, _) when shape = Array.append [| n |] (shape_of f) ->
        laned_form n f
    | _ -> f
  in
  (* Each total's running value in, and how its running value out is handed
     back: at the form [p] gave it, or at the running value's set, where a map
     whose lanes stop apart computed it there. *)
  let ins =
    Array.mapi
      (fun k (Addition (t, into, out)) ->
        let into = at k into in
        let r = running t into in
        let typed (V y as v) =
          match coerce_at (at_out k out (Nx.shape y)) y with
          | Some y -> y
          | None -> (
              match r with
              | Some r -> (
                  match coerce_at (Nx.Prim.form r) y with
                  | Some y -> y
                  | None -> unset v)
              | None -> unset v)
        in
        match r with
        | Some r when Option.is_some (coerce_at into r) ->
            ( V r,
              fun v ->
                let y = typed v in
                fun () -> replace t into y )
        | _ ->
            if Option.is_none r then accepts t out;
            ( filled ~zero:false (F into),
              fun v ->
                let y = typed v in
                fun () -> add_to t y ))
      adds
  in
  let outs, r = f (Array.map fst ins) in
  (* Every running value out is read back before any is delivered, so that
     one that raises delivers none. *)
  let deliveries = Array.mapi (fun k (_, back) -> back outs.(k)) ins in
  Array.iter (fun deliver -> deliver ()) deliveries;
  r

(* [x] added to the innermost collect or tracer that answers for [t], as its
   running value plus [x], and otherwise performed as an addition. *)
and add_to : type v s d. (v, s, d) total -> (v, s, d) Nx.t -> unit =
 fun t x ->
  match running t (Nx.Prim.form x) with
  | Some r -> replace t (Nx.Prim.form x) (accumulate ~lanes:0 r x)
  | None -> ignore (perform (Add (t, x)))

and accumulate : type v s d.
    lanes:int -> (v, s, d) Nx.t -> (v, s, d) Nx.t -> (v, s, d) Nx.t =
 fun ~lanes running x ->
  like running (perform (Accumulate { lanes; running; x })).(0)

(* [r] plus each row of [x] over its first [lanes] axes in C order, the last of
   those axes varying fastest. *)
and added : type v s d.
    lanes:int -> (v, s, d) Nx.t -> (v, s, d) Nx.t -> (v, s, d) Nx.t =
 fun ~lanes r x ->
  let shape = Nx.shape x in
  let rec over r index axis =
    if axis = lanes then
      Nx.add r (if lanes = 0 then x else Nx.get (List.rev index) x)
    else
      let r = ref r in
      for j = 0 to shape.(axis) - 1 do
        r := over !r (j :: index) (axis + 1)
      done;
      !r
  in
  over r [] 0

(* [p], a custom rule's primal, with its results and running totals alone. Where
   its residuals are its parameters, constants or results, nothing reads only
   them, and every equation is kept. *)
and values_only p ~ny =
  let no = Array.length p.outputs and na = Array.length p.adds in
  let owner = p.owner in
  let free (V r) =
    match Nx.Prim.payload owner r with
    | Some (Var n) ->
        Array.mem n p.params
        || Array.exists (fun y -> same y (V r)) (slice p.outputs 0 ny)
    | _ -> true
  in
  if Array.for_all free (slice p.outputs ny (no - na)) then
    remade ~outputs:(Array.append (slice p.outputs 0 ny) (tail p)) p
  else prune p ~outputs:(Array.init ny Fun.id)

(* A loop's sums start from its seeds, the running totals of the collects they
   reach, or else at the identity, so that a loop that runs no step adds nothing
   a total can tell. *)
and accumulators forms seeds =
  if seeds = [||] then Array.map (filled ~zero:false) forms
  else Array.copy seeds

(* [f totals], [p]'s outputs from its totals' running values in [totals], which
   run from the sums [acc] they feed, each sum's end in [acc] once it has run. A
   total starts from its sum where [p]'s running value in can take it, and
   otherwise from the identity, its end then added to the sum. *)
and feeding p feeds acc f =
  let ins =
    Array.mapi
      (fun k (Addition (_, into, _)) ->
        let (V a as v) = acc.(feeds.(k)) in
        match coerce_at into a with
        | Some _ -> (v, true)
        | None -> (filled ~zero:false (F into), false))
      p.adds
  in
  let out = f (Array.map fst ins) in
  let base = Array.length out - Array.length feeds in
  Array.iteri
    (fun k j ->
      let o = out.(base + k) in
      acc.(j) <- (if snd ins.(k) then o else add acc.(j) o))
    feeds;
  out

and evaluate p feeds acc args =
  feeding p feeds acc (fun totals -> eval ~totals p args)

and scan step ~length ~trips ~reverse ~stop ~init ~xs ~captures ~seeds =
  let nc = Array.length init in
  let no = Array.length step.outputs and na = Array.length step.adds in
  let ny = no - nc - na in
  let _, forms, feeds = sums [ step ] in
  let feeds = List.hd feeds and acc = accumulators forms seeds in
  let t = match trips with None -> length | Some v -> count v in
  if t < 0 || t > length then
    invalid_arg (Printf.sprintf "Rune: a scan of %d rows runs %d" length t);
  let carry = ref init and ys = Array.make_matrix ny length None in
  let k = ref 0 in
  while !k < t && not (stopped stop !carry) do
    let i = if reverse then t - 1 - !k else !k in
    let row = Array.map (fun (V x) -> V (Nx.get [ i ] x)) xs in
    let out =
      evaluate step feeds acc (Array.concat [ !carry; row; captures ])
    in
    carry := slice out 0 nc;
    for j = 0 to ny - 1 do
      ys.(j).(i) <- Some out.(nc + j)
    done;
    incr k
  done;
  let taken = !k in
  let ys =
    match stop with
    | Some { rows = Some Taken; _ } ->
        Array.map (fun r -> Array.sub r 0 taken) ys
    | Some _ | None -> ys
  in
  let ys =
    Array.mapi (fun j rows -> stacked_rows step.outputs.(nc + j) rows) ys
  in
  match stop with
  | None -> Array.concat [ !carry; ys; acc ]
  | Some s ->
      if not (stopped stop !carry) then
        invalid_arg
          (Printf.sprintf "%s: until is still false after max = %d steps%s"
             s.name length
             (match s.stopped with
             | Some j -> running_lane !carry.(j)
             | None -> ""));
      (* The count lies where the stop does. *)
      let count =
        match s.rows with
        | Some _ ->
            let (V f) = !carry.(s.flag) in
            [| V (Nx.scalar_at (Nx.beside f) Nx.int32 (Int32.of_int taken)) |]
        | None -> [||]
      in
      Array.concat [ !carry; count; ys; acc ]

(* Whether a scan's [carry] holds its stop. *)
and stopped stop carry =
  match stop with Some s -> stops carry.(s.flag) | None -> false

(* The rows of an output traced as [y], each computed or a zero, stacked. *)
and stacked_rows y rows =
  let f = form y in
  if rows = [||] then filled ~zero:true (stacked 0 f)
  else
    stack f
      (Array.to_list
         (Array.map (function Some v -> v | None -> filled ~zero:true f) rows))

(* An [int32] count. *)
and count (V x) =
  match D.equal_witness (Nx.dtype x) Nx.int32 with
  | Some Type.Equal -> Int32.to_int (Nx.item [] x : int32)
  | None -> invalid_arg "Rune: a count that is not an int32"

(* The lanes a map's iterate names when it runs out of steps: of its lanes'
   stops [flags], the first still false, each axis's position. *)
and running_lane (V flags) =
  match D.equal_witness (Nx.dtype flags) Nx.bool with
  | None -> ""
  | Some Type.Equal ->
      let all = (Nx.to_array flags : bool array) in
      let rec first i =
        if i >= Array.length all || not all.(i) then i else first (i + 1)
      in
      lane_names (Nx.shape flags) (first 0)

and lane_names shape i =
  if i >= Array.fold_left ( * ) 1 shape then ""
  else
    let index = Array.make (Array.length shape) 0 and rest = ref i in
    for d = Array.length shape - 1 downto 0 do
      index.(d) <- !rest mod shape.(d);
      rest := !rest / shape.(d)
    done;
    Nx.Prim.lanes_named index

(* Pruning *)

and select p ~outputs =
  remade
    ~outputs:
      (Array.append (Array.map (fun k -> p.outputs.(k)) outputs) (tail p))
    p

(* The equation that makes each variable of [p], or [-1] for a parameter. An
   equation's results run from its base to the next one's, past any parameter
   between them: a capture's variable is numbered where the trace meets it. *)
and makers p =
  let makers = Array.make p.slots (-1) in
  Array.iteri
    (fun e eq ->
      match eq with
      | Op { op = Check _; _ } -> ()
      | Op { base; _ } | Do { base; _ } ->
          if base < p.slots then makers.(base) <- e)
    p.eqns;
  let last = ref (-1) in
  Array.iteri
    (fun v e -> if e >= 0 then last := e else makers.(v) <- !last)
    makers;
  Array.iter (fun v -> makers.(v) <- -1) p.params;
  makers

(* Whether a run of [eq] is needed whatever reads its results. *)
and acts eq = checking eq || emitting eq || calling eq

(* The equations [outputs] need, from the last: [read e eq live] is what the
   needed equation [e] reads, given which variables are read so far. Those
   equations, and the variables read. *)
and needed p ~outputs read =
  let live = Array.make p.slots false in
  let makers = makers p in
  let used = Array.make (Array.length p.eqns) false in
  let mark (V x) =
    match Nx.Prim.payload p.owner x with
    | Some (Var n) ->
        live.(n) <- true;
        if makers.(n) >= 0 then used.(makers.(n)) <- true
    | _ -> ()
  in
  List.iter mark outputs;
  for e = Array.length p.eqns - 1 downto 0 do
    let eq = p.eqns.(e) in
    used.(e) <- used.(e) || acts eq;
    if used.(e) then List.iter mark (read eq live)
  done;
  (used, live)

and prune p ~outputs =
  let outputs =
    Array.append (Array.map (fun k -> p.outputs.(k)) outputs) (tail p)
  in
  let reads eq _ =
    match eq with Op { op; _ } -> operands_of op | Do { c; _ } -> operands c
  in
  let used, _ = needed p ~outputs:(Array.to_list outputs) reads in
  let eqns = List.filteri (fun e _ -> used.(e)) (Array.to_list p.eqns) in
  remade ~eqns:(Array.of_list eqns) ~outputs p

and operands_of : type r. r Nx.Prim.t -> value list =
 fun op ->
  let (Nx.Prim.Operands xs) = Nx.Prim.operands op in
  List.map (fun (Nx.Prim.Any x) -> V x) xs

(* What a run reads *)

let masked mask a = List.filteri (fun k _ -> mask.(k)) (Array.to_list a)

(* Which parameters of [p] the mask [live] over its variables reads. *)
let params_in p live = Array.map (fun v -> live.(v)) p.params

(* The loops analysed so far, each with the results read of it: a loop is asked
   about again at each round of the loops around it. *)
type analysed = (construct * bool array * (bool array * bool array)) list ref

let rec live_in (seen : analysed) p ~outputs =
  let na = Array.length p.adds in
  let outputs = Array.append outputs (Array.make na true) in
  let reads eq live =
    match eq with
    | Op { op; _ } -> operands_of op
    | Do { c; base } ->
        let n = Array.length (forms c) in
        run_operands seen c ~results:(Array.sub live base n)
  in
  snd (needed p ~outputs:(masked outputs p.outputs) reads)

(* The operands of [c] a run reads to compute [results] of its results. A run
   computes no derivative, so it reads nothing a root's derivative alone
   does. *)
and run_operands seen c ~results =
  let over body args seeds =
    let no = Array.length body.outputs - Array.length body.adds in
    let live = live_in seen body ~outputs:(Array.sub results 0 no) in
    masked (params_in body live) args @ Array.to_list seeds
  in
  match c with
  | Root { solution; _ } -> masked results solution
  | Call { body; args; seeds; _ } | Remat { body; args; seeds; _ } ->
      over body args seeds
  | Scan { step; trips; init; xs; captures; seeds; _ } ->
      let carries, live = loop_live_in seen c ~results in
      let at = Array.length init in
      let read = params_in step live in
      let rows = Array.sub read at (Array.length xs) in
      let caps =
        Array.sub read (at + Array.length xs) (Array.length captures)
      in
      Option.to_list trips @ masked carries init @ masked rows xs
      @ masked caps captures @ Array.to_list seeds
  | c -> operands c

and loop_live_in seen c ~results =
  let known (c', r, _) = c' == c && r = results in
  match (List.find_opt known !seen, c) with
  | Some (_, _, l), _ -> l
  | None, Scan { step; init; stop; _ } ->
      let nc = Array.length init and na = Array.length step.adds in
      let ny = Array.length step.outputs - nc - na in
      let nk = match stop with Some { rows = Some _; _ } -> 1 | _ -> 0 in
      let carries = Array.sub results 0 nc in
      let keep k = carries.(k) <- true in
      Option.iter
        (fun (s : stop) ->
          keep s.flag;
          Option.iter keep s.stopped)
        stop;
      let ys = Array.sub results (nc + nk) ny in
      (* A trip reads a carry for the next one, until no more are read. *)
      let rec settle () =
        let live = live_in seen step ~outputs:(Array.append carries ys) in
        let read = params_in step live in
        let more = ref false in
        for k = 0 to nc - 1 do
          if read.(k) && not carries.(k) then begin
            carries.(k) <- true;
            more := true
          end
        done;
        if !more then settle () else live
      in
      let l = (carries, settle ()) in
      seen := (c, results, l) :: !seen;
      l
  | None, _ -> invalid_arg "Rune: a loop's live carries"

let live p ~outputs = live_in (ref []) p ~outputs
let loop_live c ~results = loop_live_in (ref []) c ~results

(* A total and the sum of [f]'s additions to it in {!gathered}. *)
type gathered =
  | Gathered : ('v, 's, 'd) total * ('v, 's, 'd) Nx.t ref -> gathered

let gathered f =
  let sums = ref [] in
  (* A sum is of one total at one placement and shape: another is asked of
     the collect around, which may refuse it. *)
  let find : type v s d.
      (v, s, d) total ->
      d Nx.Placement.t ->
      int array ->
      (v, s, d) Nx.t ref option =
   fun t p shape ->
    List.find_map
      (fun (Gathered (u, r)) : (v, s, d) Nx.t ref option ->
        match same_total u (Nx.placement !r) t p with
        | Some Type.Equal when Nx.shape !r = shape -> Some r
        | _ -> None)
      !sums
  in
  let answer (type a) (e : a Effect.t) : a option =
    match e with
    | Running (t, f) -> (
        match find t f.placement (shape_of f) with
        | Some r -> Some (Some !r)
        | None when Option.is_none (running t f) -> Some None
        | None ->
            let shape = shape_of f and zero = Nx_kernel.neutral Add f.dtype in
            let r = ref (Nx.full_at f.placement f.dtype shape zero) in
            sums := Gathered (t, r) :: !sums;
            Some (Some !r))
    | Replace (t, f, x) -> (
        match find t f.placement (shape_of f) with
        | Some r ->
            r := x;
            Some ()
        | None -> None)
    | _ -> None
  in
  let y = handle { answer } f () in
  List.iter (fun (Gathered (t, r)) -> add_to t !r) (List.rev !sums);
  y

(* A total's running value, where a collect or a tracer answers for it. *)
type seed = Seed : ('v, 's, 'd) total * ('v, 's, 'd) Nx.t -> seed | Unseeded

(* A loop asks each total it adds to for its running value and chains its
   additions from it, then hands the chain's end back; a total none answers for
   receives the chain as one addition. Another construct's running totals out,
   chains from the identity, are added to their totals. *)
let run c =
  let adds = additions c in
  let ns = seeded_count c in
  let seeds =
    Array.mapi
      (fun k (Addition (t, _, f)) ->
        if k >= ns then Unseeded
        else match running t f with Some v -> Seed (t, v) | None -> Unseeded)
      adds
  in
  (* An addition a collect would refuse raises before the construct runs, so
     that it delivers none, also where no trace met the addition. *)
  Array.iteri
    (fun k (Addition (t, _, f)) ->
      match seeds.(k) with Unseeded -> admits t f | Seed _ -> ())
    adds;
  let c =
    if Array.for_all (fun s -> s = Unseeded) seeds then c
    else
      let fs = forms c in
      let base = Array.length fs - Array.length adds in
      with_seeds c
        (Array.init ns (fun k ->
             match seeds.(k) with
             | Seed (_, v) -> V v
             | Unseeded -> filled ~zero:false fs.(base + k)))
  in
  let r = perform c in
  let base = Array.length r - Array.length adds in
  (* Every sum is read back before any is delivered. *)
  let deliveries =
    Array.mapi
      (fun k (Addition (t, _, f)) ->
        let set = Nx.Placement.devices f.placement in
        match seeds.(k) with
        | Seed (u, v) -> (
            (* The chain's end lies where its seed does. *)
            match same_total u (Nx.placement v) t f.placement with
            | Some Type.Equal ->
                let y = like v r.(base + k) in
                fun () -> replace t f y
            | None -> invalid_arg "Rune: a seed of another total")
        | Unseeded ->
            let y = cast f.dtype set r.(base + k) in
            fun () -> add_to t y)
      adds
  in
  Array.iter (fun deliver -> deliver ()) deliveries;
  r

(* Printing

   One naming context covers a program and the programs it carries: each
   program's variables are numbered from where the previous one's end, so no two
   programs share a name, and the constants every one of them reads are numbered
   once, in the order they are first read, and declared at the top. *)

type names = {
  mutable constants : value list;
  mutable axes : axis list;  (** The maps named, in the order first seen. *)
  mutable next : int;
  mutable bases : (t * int) list;
}

let rec mentions a (p : t) =
  Array.exists
    (function
      | Op _ -> false
      | Do { c = Lanes (b, _) | Lane_index (b, _, _); _ } when same_axis a b ->
          true
      | Do { c; _ } -> List.exists (mentions a) (carried c))
    p.eqns

let widen (p : t) ~at n =
  let np = Array.length p.params - Array.length p.adds in
  let slot = Array.make n (-1) in
  Array.iteri (fun k j -> slot.(j) <- p.params.(k)) at;
  let next = ref p.slots in
  let fresh s =
    if s >= 0 then s
    else begin
      incr next;
      !next - 1
    end
  in
  let params = Array.map fresh slot in
  {
    p with
    params = Array.append params (slice p.params np (Array.length p.params));
    slots = !next;
  }

type origin = Arg of int | Value of value

let moved_apart (p : t) ~first ~args ~reads =
  let owner = p.owner and na = Array.length args in
  let nmoves = Array.fold_left (fun a (_, ms) -> a + List.length ms) 0 reads in
  (* The new arguments take variables [0] to [na - 1] and the links' results the
     next ones, in order; [p]'s variables follow. An argument read as a value
     itself is that value. *)
  let shift = na + nmoves in
  let renamed = Array.init p.slots (fun k -> k + shift) in
  let values = Hashtbl.create 1 in
  let next = ref na and prologue = ref [] in
  let var (type v s d) (y : (v, s, d) Nx.t) =
    match Nx.Prim.payload owner y with
    | Some (Var n) -> n
    | _ -> invalid_arg "Rune: a moved parameter"
  in
  let emit (type r) by (op : r Nx.Prim.t) =
    let base = !next in
    incr next;
    let y =
      Nx.Prim.results ~by
        (fun _ form -> Nx.Prim.traced owner form (Var base))
        op
    in
    prologue := Op { by; op; base } :: !prologue;
    y
  in
  Array.iteri
    (fun j (origin, links) ->
      let param = p.params.(first + j) in
      let start =
        match origin with
        | Arg s ->
            let (F f) = args.(s) in
            V (Nx.Prim.traced owner f (Var s))
        | Value v -> v
      in
      match (origin, links) with
      | Value v, [] -> Hashtbl.replace values param v
      | _ ->
          let (V y) =
            List.fold_left
              (fun (V x) (by, link) ->
                match link with
                | Moved mv -> V (emit by (Nx.Prim.Move (mv, x)))
                | Bitcast dt -> V (emit by (Nx.Prim.Bitcast (dt, x))))
              start links
          in
          renamed.(param) <- var y)
    reads;
  let m =
    {
      f =
        (fun (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t ->
          match Nx.Prim.payload owner x with
          | Some (Var k) -> (
              match Hashtbl.find_opt values k with
              | Some v -> like x v
              | None -> Nx.Prim.traced owner (Nx.Prim.form x) (Var renamed.(k)))
          | _ -> x);
    }
  in
  let eqns =
    Array.map
      (function
        | Op { by; op; base } ->
            Op { by; op = Nx.Prim.map m.f op; base = base + shift }
        | Do { c; base } -> Do { c = map_operands m c; base = base + shift })
      p.eqns
  in
  let nr = Array.length reads in
  let params =
    Array.concat
      [
        Array.map (fun k -> renamed.(k)) (slice p.params 0 first);
        Array.init na Fun.id;
        Array.map
          (fun k -> renamed.(k))
          (slice p.params (first + nr) (Array.length p.params));
      ]
  in
  make ~owner ~params
    (List.rev_append !prologue (Array.to_list eqns))
    ~outputs:(map_values m p.outputs) ~adds:p.adds ~slots:(p.slots + shift)

let moved (p : t) ~first ~args ~reads =
  (* Each argument its own new one, read as it is: [p] itself. *)
  let own j = function
    | Arg s, [] -> s = j
    | Arg _, _ :: _ | Value _, _ -> false
  in
  if
    Array.length args = Array.length reads
    && Array.for_all Fun.id (Array.mapi own reads)
  then p
  else moved_apart p ~first ~args ~reads

let unite traced ~params =
  let union = ref [] in
  let position v =
    let rec go j = function
      | [] ->
          union := !union @ [ v ];
          j
      | u :: rest -> if same u v then j else go (j + 1) rest
    in
    go 0 !union
  in
  let ats =
    Array.map
      (fun (_, own) ->
        Array.append (Array.init params Fun.id)
          (Array.map (fun v -> params + position v) own))
      traced
  in
  let captures = Array.of_list !union in
  let n = params + Array.length captures in
  (Array.map2 (fun (p, _) at -> widen p ~at n) traced ats, captures)

let rec reads_lanes ?(index = true) (p : t) =
  Array.exists
    (function
      | Op _ -> false
      | Do { c = Lanes _; _ } -> true
      | Do { c = Lane_index _; _ } -> index
      | Do { c; _ } -> List.exists (reads_lanes ~index) (carried c))
    p.eqns

let owned (p : t) (V x) =
  match Nx.Prim.payload p.owner x with Some (Var _) -> true | _ -> false

let rec register names (p : t) =
  (* A program carried twice prints once at the base it first took. *)
  if not (List.mem_assq p names.bases) then begin
    names.bases <- (p, names.next) :: names.bases;
    names.next <- names.next + p.slots
  end;
  let axis a =
    if not (List.mem a names.axes) then names.axes <- names.axes @ [ a ]
  in
  let see v =
    if (not (owned p v)) && not (List.exists (same v) names.constants) then
      names.constants <- names.constants @ [ v ]
  in
  Array.iter
    (function
      | Op { op; _ } ->
          let (Operands xs) = Nx.Prim.operands op in
          List.iter (fun (Nx.Prim.Any x) -> see (V x)) xs
      | Do { c; _ } ->
          (match c with
          | Lanes (a, _) | Lane_index (a, _, _) -> axis a
          | _ -> ());
          List.iter see (operands c);
          List.iter (register names) (carried c))
    p.eqns;
  Array.iter see p.outputs

let base names p = List.assq p names.bases

let pp_name names (p : t) ppf (V x as v) =
  match Nx.Prim.payload p.owner x with
  | Some (Var n) -> Format.fprintf ppf "%%%d" (base names p + n)
  | _ ->
      let rec find k = function
        | [] -> k
        | u :: rest -> if same u v then k else find (k + 1) rest
      in
      Format.fprintf ppf "c%d" (find 0 names.constants)

let comma ppf () = Format.pp_print_string ppf ", "

(* A map's number in the printout: the order the program first names it. *)
let map_number names a =
  let rec find k = function
    | [] -> k
    | b :: rest -> if b = a then k else find (k + 1) rest
  in
  find 0 names.axes

let pp_names names p ppf vs =
  Format.pp_print_list ~pp_sep:comma (pp_name names p) ppf vs

let pp_form ppf (F f) =
  let shape = Iarray.to_array (Nx_array.Layout.shape f.layout) in
  Format.fprintf ppf "%a %a at %a" Nx.pp_dtype f.dtype Nx.pp_shape shape
    Nx.Placement.pp f.placement

(* The forms of an operation's results, as eager computation gives them. *)
let result_forms (p : t) ~by op =
  let forms = ref [] in
  ignore
    (Nx.Prim.results ~by
       (fun k f ->
         forms := (k, F f) :: !forms;
         Nx.Prim.traced p.owner f (Var k))
       op);
  List.map snd (List.sort (fun (a, _) (b, _) -> Int.compare a b) !forms)

(* The variables a construct's results bind: from [base] to the next equation's,
   those its program's parameters take aside. *)
let construct_results (p : t) i base =
  let next =
    if i + 1 < Array.length p.eqns then
      match p.eqns.(i + 1) with Op { base; _ } | Do { base; _ } -> base
    else p.slots
  in
  List.filter
    (fun n -> not (Array.mem n p.params))
    (List.init (Int.max 0 (next - base)) (fun k -> base + k))

(* Replays *)

(* Whether evaluating [c] runs a callback. *)
let rec runs = function
  | Callback _ -> true
  | c -> List.exists runs_in (programs_run c)

and runs_in p =
  Array.exists (function Do { c; _ } -> runs c | Op _ -> false) p.eqns

let rec unsplit p =
  Array.exists
    (function
      | Do { c = Solve _ as c; _ } -> runs c
      | Do { c; _ } -> List.exists unsplit (programs_run c)
      | Op _ -> false)
    p.eqns

let replayed p ~unknown =
  let dep = Array.make p.slots false in
  Array.iteri (fun k u -> if u then dep.(p.params.(k)) <- true) unknown;
  let reads (V x) =
    match Nx.Prim.payload p.owner x with Some (Var n) -> dep.(n) | _ -> false
  in
  let kept = ref [] and replayable = ref true in
  let keeps i eq =
    match eq with
    | Op { op; base; _ } ->
        let (Nx.Prim.Operands xs) = Nx.Prim.operands op in
        if List.exists (fun (Nx.Prim.Any x) -> reads (V x)) xs then
          List.iter (fun n -> dep.(n) <- true) (construct_results p i base);
        false
    | Do { c; base } ->
        let unknown = List.exists reads (operands c) in
        if unknown then
          List.iter (fun n -> dep.(n) <- true) (construct_results p i base);
        if not (runs c) then false
        else begin
          (* Kept only where it computes on known values alone: its results
             are then values to keep, and dropping it drops no addition or
             emission. *)
          if unknown || emitting eq || additions c <> [||] then
            replayable := false;
          Array.iteri
            (fun k (F f) ->
              kept := V (Nx.Prim.traced p.owner f (Var (base + k))) :: !kept)
            (forms c);
          true
        end
  in
  let eqns =
    List.filteri (fun i eq -> not (keeps i eq)) (Array.to_list p.eqns)
  in
  if not !replayable then None
  else
    let kept = Array.of_list (List.rev !kept) in
    let na = Array.length p.adds in
    let no = Array.length p.outputs - na in
    let ni = Array.length p.params - na in
    let var (V x) =
      match Nx.Prim.payload p.owner x with
      | Some (Var n) -> n
      | _ -> invalid_arg "Rune: a replay's kept value"
    in
    let keeping =
      remade ~outputs:(Array.concat [ slice p.outputs 0 no; kept; tail p ]) p
    in
    let params =
      Array.concat
        [ slice p.params 0 ni; Array.map var kept; slice p.params ni (ni + na) ]
    in
    let replay =
      make ~owner:p.owner ~params eqns ~outputs:p.outputs ~adds:p.adds
        ~slots:p.slots
    in
    Some (keeping, replay)

(* Outlining *)

(* Whether [eq] stays in an outlined program: it runs a callback, or adds to a
   total, which no compiled program does. *)
let hosted = function
  | Do { c = Add _; _ } -> true
  | Do { c; _ } -> runs c
  | Op _ -> false

let rec outlined ~fresh ~name ~compile (p : t) =
  if not (runs_in p) then p
  else
    let owner = p.owner and n = Array.length p.eqns in
    let var (V x) =
      match Nx.Prim.payload owner x with Some (Var k) -> Some k | _ -> None
    in
    let reads = function
      | Op { op; _ } ->
          let (Nx.Prim.Operands xs) = Nx.Prim.operands op in
          List.map (fun (Nx.Prim.Any x) -> V x) xs
      | Do { c; _ } -> operands c
    in
    (* The variables each equation binds. *)
    let binds =
      Array.mapi
        (fun i -> function
          | Op { by; op; base } ->
              List.mapi (fun k _ -> base + k) (result_forms p ~by op)
          | Do { c; base } -> (
              match forms c with
              | fs -> List.init (Array.length fs) (fun k -> base + k)
              | exception Invalid_argument _ -> construct_results p i base))
        p.eqns
    in
    (* Each variable's equation, [-1] for a parameter; its last reader, [n] for
       an output; and a value of it as read. *)
    let def = Array.make p.slots (-1) in
    Array.iteri (fun i ks -> List.iter (fun k -> def.(k) <- i) ks) binds;
    let last = Array.make p.slots (-1) and value = Array.make p.slots None in
    let see i v =
      match var v with
      | Some k ->
          last.(k) <- Int.max last.(k) i;
          if Option.is_none value.(k) then value.(k) <- Some v
      | None -> ()
    in
    Array.iteri (fun i eq -> List.iter (see i) (reads eq)) p.eqns;
    Array.iter (see n) p.outputs;
    let value k = Option.get value.(k) in
    (* Every equation's results bind fresh variables from [p.slots], a stretch's
       and a hosted equation's alike, so that each equation's variables run up
       to the next one's base, as {!prune} reads them. *)
    let renamed = Array.make p.slots (-1) and next = ref p.slots in
    let m =
      {
        f =
          (fun (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t ->
            match Nx.Prim.payload owner x with
            | Some (Var k) when renamed.(k) >= 0 ->
                Nx.Prim.traced owner (Nx.Prim.form x) (Var renamed.(k))
            | _ -> x);
      }
    in
    let eqns = ref [] and stamp = Array.make p.slots (-1) in
    let received = ref [] in
    (* Equations [i] to [j - 1] as one call, over the variables they read from
       before [i], to those read from [j] on. *)
    let stretch i j =
      let ins = ref [] and outs = ref [] in
      for e = i to j - 1 do
        List.iter
          (fun v ->
            match var v with
            | Some k when def.(k) < i && stamp.(k) <> i ->
                stamp.(k) <- i;
                ins := k :: !ins
            | _ -> ())
          (reads p.eqns.(e));
        List.iter (fun k -> if last.(k) >= j then outs := k :: !outs) binds.(e)
      done;
      let ins = List.rev !ins and outs = List.rev !outs in
      let body =
        make ~owner ~params:(Array.of_list ins)
          (Array.to_list (slice p.eqns i j))
          ~outputs:(Array.of_list (List.map value outs))
          ~adds:[||] ~slots:p.slots
      in
      if outs <> [] || body.emits || checks body then begin
        let args = List.map (fun k -> map_values m [| value k |]) ins in
        let forms =
          List.map
            (fun k ->
              let (F f) = form (value k) in
              F { f with layout = contiguous (shape_of f) })
            ins
        in
        let site = site ~name ~compile body (Array.of_list forms) in
        let c = Call { body; args = Array.concat args; site; seeds = [||] } in
        eqns := Do { c; base = !next } :: !eqns;
        List.iter
          (fun k ->
            renamed.(k) <- !next;
            incr next)
          outs
      end
    in
    let start = ref 0 in
    Array.iteri
      (fun i eq ->
        match eq with
        | Do { c; base } when hosted eq ->
            if !start < i then stretch !start i;
            let c = inner ~name ~compile (map_operands m c) in
            List.iter
              (fun v ->
                Option.iter (fun k -> received := k :: !received) (var v))
              (operands c);
            let at = !next in
            eqns := Do { c; base = at } :: !eqns;
            List.iter
              (fun k ->
                renamed.(k) <- at + k - base;
                next := Int.max !next (at + k - base + 1))
              binds.(i);
            start := i + 1
        | Op _ | Do _ -> ())
      p.eqns;
    if !start < n then stretch !start n;
    let outputs = map_values m p.outputs in
    if fresh then
      copied ~name ~compile owner eqns next ~received:!received outputs;
    make ~owner ~params:p.params (List.rev !eqns) ~outputs ~adds:p.adds
      ~slots:!next

(* Each of [outputs] that is no stretch's result, one an earlier output is
   already, or one a hosted equation reads ([received]), which a callback may
   keep, replaced by the result of one more call, which returns its arguments: a
   compiled program returns each in memory of its own. *)
and copied ~name ~compile owner eqns next ~received outputs =
  let var (V x) =
    match Nx.Prim.payload owner x with Some (Var k) -> Some k | _ -> None
  in
  let called = Array.make !next false in
  List.iter
    (function
      | Do { c = Call { body; _ } as c; base } when not (runs c) ->
          for k = base to base + Array.length body.outputs - 1 do
            called.(k) <- true
          done
      | Do _ | Op _ -> ())
    !eqns;
  List.iter (fun k -> called.(k) <- false) received;
  let routed = ref [] in
  Array.iteri
    (fun j v ->
      match var v with
      | Some k when called.(k) -> called.(k) <- false
      | Some _ | None -> routed := j :: !routed)
    outputs;
  let routed = Array.of_list (List.rev !routed) in
  if routed <> [||] then begin
    let ins = ref [] in
    Array.iter
      (fun j ->
        match var outputs.(j) with
        | Some k when not (List.mem_assoc k !ins) ->
            ins := (k, outputs.(j)) :: !ins
        | Some _ | None -> ())
      routed;
    let ins = Array.of_list (List.rev !ins) in
    let body =
      make ~owner ~params:(Array.map fst ins) []
        ~outputs:(Array.map (fun j -> outputs.(j)) routed)
        ~adds:[||] ~slots:!next
    in
    let forms =
      Array.map
        (fun (_, v) ->
          let (F f) = form v in
          F { f with layout = contiguous (shape_of f) })
        ins
    in
    let site = site ~name ~compile body forms in
    let args = Array.map snd ins in
    eqns :=
      Do { c = Call { body; args; site; seeds = [||] }; base = !next } :: !eqns;
    Array.iter
      (fun j ->
        let (V x) = outputs.(j) in
        outputs.(j) <- V (Nx.Prim.traced owner (Nx.Prim.form x) (Var !next));
        incr next)
      routed
  end

(* [c] with each program it evaluates outlined. *)
and inner ~name ~compile c =
  let o = outlined ~fresh:false ~name ~compile in
  match c with
  | Scan s -> Scan { s with step = o s.step }
  | Switch s -> Switch { s with branches = Array.map o s.branches }
  | Remat r -> Remat { r with body = o r.body }
  | Custom r -> Custom { r with primal = o r.primal }
  | Linear r -> Linear { r with apply = Option.map o r.apply }
  | c -> c

let outline ~name ~compile p = outlined ~fresh:true ~name ~compile p

let rec pp_program names ~indent ppf (p : t) =
  let pad = String.make indent ' ' in
  let b = base names p in
  let var ppf n = Format.fprintf ppf "%%%d" (b + n) in
  let na = Array.length p.adds in
  let ni = Array.length p.params - na in
  let params = Array.to_list p.params in
  Format.fprintf ppf "%sprogram (%a)" pad
    (Format.pp_print_list ~pp_sep:comma var)
    (List.filteri (fun i _ -> i < ni) params);
  if na > 0 then
    Format.fprintf ppf ", totals (%a)"
      (Format.pp_print_list ~pp_sep:comma var)
      (List.filteri (fun i _ -> i >= ni) params);
  Array.iteri (fun i e -> pp_eqn names ~indent p i ppf e) p.eqns;
  let outs = Array.to_list p.outputs in
  let n = List.length outs - na in
  Format.fprintf ppf "@\n%s  return %a" pad (pp_names names p)
    (List.filteri (fun i _ -> i < n) outs);
  if na > 0 then
    Format.fprintf ppf "@\n%s  totals %a" pad (pp_names names p)
      (List.filteri (fun i _ -> i >= n) outs)

and pp_eqn names ~indent (p : t) i ppf eqn =
  let pad = String.make (indent + 2) ' ' in
  let b = base names p in
  let lhs ppf results =
    match results with
    | [] -> ()
    | _ ->
        Format.fprintf ppf "%a = "
          (Format.pp_print_list ~pp_sep:comma (fun ppf (n, form) ->
               Format.fprintf ppf "%%%d : %a" (b + n) pp_form form))
          results
  in
  match eqn with
  | Op { by; op; base } ->
      let forms = result_forms p ~by op in
      let (Operands xs) = Nx.Prim.operands op in
      Format.fprintf ppf "@\n%s%a%a" pad lhs
        (List.mapi (fun k f -> (base + k, f)) forms)
        Nx.Prim.pp op;
      if xs <> [] then
        Format.fprintf ppf "@\n%s  with %a" pad
          (Format.pp_print_list ~pp_sep:comma (fun ppf (k, v) ->
               Format.fprintf ppf "x%d = %a" k (pp_name names p) v))
          (List.mapi (fun k (Nx.Prim.Any x) -> (k, V x)) xs)
  | Do { c; base } ->
      let ns = construct_results p i base in
      let forms =
        match forms c with
        | fs when Array.length fs = List.length ns -> Array.to_list fs
        | _ | (exception Invalid_argument _) -> []
      in
      let results =
        if forms = [] then List.map (fun n -> (n, None)) ns
        else List.map2 (fun n f -> (n, Some f)) ns forms
      in
      Format.fprintf ppf "@\n%s%a%a" pad
        (fun ppf rs ->
          match rs with
          | [] -> ()
          | _ ->
              Format.fprintf ppf "%a = "
                (Format.pp_print_list ~pp_sep:comma (fun ppf (n, f) ->
                     match f with
                     | Some f ->
                         Format.fprintf ppf "%%%d : %a" (b + n) pp_form f
                     | None -> Format.fprintf ppf "%%%d" (b + n)))
                rs)
        results
        (pp_construct names ~indent:(indent + 2) p)
        c

and pp_construct names ~indent (p : t) ppf c =
  let pad = String.make indent ' ' in
  let value = pp_name names p and values = pp_names names p in
  let program ppf q =
    Format.fprintf ppf "@\n%a" (pp_program names ~indent:(indent + 4)) q
  in
  let seeded_from ppf seeds =
    if seeds <> [||] then
      Format.fprintf ppf ", seeds (%a)" values (Array.to_list seeds)
  in
  match c with
  | Detach x -> Format.fprintf ppf "detach %a" value (V x)
  | Callback c ->
      Format.fprintf ppf "callback (%a)" values (Array.to_list c.args)
  | Emit (Emission e) ->
      Format.fprintf ppf "emit to probe %d at site %d, %d lanes (%a)"
        (probe_id e.probe) e.site e.lead values (Array.to_list e.values)
  | Lanes (a, x) ->
      Format.fprintf ppf "lanes of map %d %a" (map_number names a) value (V x)
  | Lane_index (a, _, None) ->
      Format.fprintf ppf "lane_index of map %d" (map_number names a)
  | Lane_index (a, _, Some x) ->
      Format.fprintf ppf "lane_index of map %d beside %a" (map_number names a)
        value (V x)
  | Add (_, x) -> Format.fprintf ppf "add %a" value (V x)
  | Accumulate { lanes = 0; running; x } ->
      Format.fprintf ppf "accumulate %a + %a" value (V running) value (V x)
  | Accumulate { lanes; running; x } ->
      Format.fprintf ppf "accumulate %a + the rows over %d axes of %a" value
        (V running) lanes value (V x)
  | Scan { step; length; trips; reverse; stop; init; xs; captures; seeds } ->
      Format.fprintf ppf "scan %d rows%a%s%a, init (%a), xs (%a), captures (%a)"
        length
        (fun ppf -> function
          | Some t -> Format.fprintf ppf ", the first %a" value t | None -> ())
        trips
        (if reverse then " last first" else "")
        (fun ppf -> function
          | None -> ()
          | Some s ->
              Format.fprintf ppf ", until carry %d holds%s" s.flag
                (match s.rows with
                | None -> ""
                | Some Taken -> ", stacking the steps taken"
                | Some Max -> ", stacking every row"))
        stop values (Array.to_list init) values (Array.to_list xs) values
        (Array.to_list captures);
      seeded_from ppf seeds;
      Format.fprintf ppf "@\n%s  step%a" pad program step
  | Call { body; args; seeds; _ } ->
      Format.fprintf ppf "call (%a)%a@\n%s  body%a" values (Array.to_list args)
        seeded_from seeds pad program body
  | Remat { body; args; seeds; differentiated } ->
      Format.fprintf ppf "%s (%a)%a@\n%s  body%a"
        (if differentiated then "differentiated remat" else "remat")
        values (Array.to_list args) seeded_from seeds pad program body
  | Switch { index; branches; captures; seeds; _ } ->
      Format.fprintf ppf "switch %a (%a)%a" values [ index ] values
        (Array.to_list captures) seeded_from seeds;
      Array.iteri
        (fun k b -> Format.fprintf ppf "@\n%s  branch %d%a" pad k program b)
        branches
  | Operator { transposed; lanes; args; data; _ } ->
      Format.fprintf ppf "operator%s%s (%a) of (%a)"
        (if transposed then " transposed" else "")
        (String.concat ""
           (List.map (fun (n, _) -> Printf.sprintf " over %d lanes" n) lanes))
        values (Array.to_list args) values (Array.to_list data)
  | Root { name; system; solution; theta; captures } ->
      Format.fprintf ppf "%s (%a) of (%a), captures (%a)@\n%s  residual%a" name
        values (Array.to_list solution) values (Array.to_list theta) values
        (Array.to_list captures) pad program system.residual
  | Attention_linear { transposed; data; args; _ } ->
      Format.fprintf ppf "Nx.attention's derivative%s (%a) at (%a)"
        (if transposed then " transposed" else "")
        values (Array.to_list args) values (Array.to_list data)
  | Solve { name; system; transposed; b; data; captures } ->
      Format.fprintf ppf "%s solve%s (%a) of (%a), captures (%a)@\n%s  solve%a"
        name
        (if transposed then " transposed" else "")
        values (Array.to_list b) values (Array.to_list data) values
        (Array.to_list captures) pad program system.solve
  | Custom { name; primal; derivative; args; captures; seeds; _ } ->
      let kind, d =
        match derivative with
        | Tangent d -> ("tangent map", d)
        | Pullback d -> ("pullback", d)
      in
      Format.fprintf ppf "%s (%a), captures (%a)%a@\n%s  primal%a@\n%s  %s%a"
        name values (Array.to_list args) values (Array.to_list captures)
        seeded_from seeds pad program primal pad kind program d
  | Linear { name; apply; transpose; args; captures; residuals; _ } ->
      Format.fprintf ppf "linear %s (%a), captures (%a), residuals (%a)" name
        values (Array.to_list args) values (Array.to_list captures) values
        (Array.to_list residuals);
      Option.iter
        (fun a -> Format.fprintf ppf "@\n%s  function%a" pad program a)
        apply;
      match transpose with
      | Traced t -> Format.fprintf ppf "@\n%s  transpose%a" pad program t
      | Host _ -> Format.fprintf ppf "@\n%s  transpose on values" pad

let pp ppf p =
  let names = { constants = []; axes = []; next = 0; bases = [] } in
  register names p;
  List.iteri
    (fun k v -> Format.fprintf ppf "c%d : %a@\n" k pp_form (form v))
    names.constants;
  pp_program names ~indent:0 ppf p

let differentiating f =
  let answer (type a) (e : a Effect.t) : a option =
    match e with Differentiated -> Some true | _ -> None
  in
  handle { answer } f ()

(* Probes silenced *)

(* A construct leaving the extent is answered outside it, where its emissions
   would offer: it is performed without them. *)
let silenced f =
  let answer (type a) (e : a Effect.t) : a option =
    match e with
    | Open _ -> Some false
    | Construct { c = Some (Emit _) } -> Some [||]
    | Construct { c = Some c } when List.exists (fun p -> p.emits) (carried c)
      ->
        Some (perform (quiet c))
    | _ -> None
  in
  handle { answer } f ()

(* Whether [p] or a program it carries emits to a probe a collect of which is
   open. *)
let rec observed p =
  p.emits
  && Array.exists
       (function
         | Do { c = Emit (Emission e); _ } -> opened e.probe
         | Do { c; _ } -> List.exists observed (carried c)
         | Op _ -> false)
       p.eqns

(* Whether an emission in [p] reads a value computed from one of the parameters
   [from] marks: a construct reading one whose programs emit is taken to. *)
let emits_from p from =
  p.emits
  &&
  let tainted = Array.make p.slots false and param = Array.make p.slots false in
  Array.iter (fun s -> param.(s) <- true) p.params;
  Array.iteri
    (fun k s -> if k < Array.length from && from.(k) then tainted.(s) <- true)
    p.params;
  let reads (type v s d) (x : (v, s, d) Nx.t) =
    match Nx.Prim.payload p.owner x with
    | Some (Var n) -> tainted.(n)
    | _ -> false
  in
  let n = Array.length p.eqns in
  let base = function Op { base; _ } | Do { base; _ } -> base in
  let found = ref false in
  Array.iteri
    (fun e eq ->
      let read =
        match eq with
        | Op { op; _ } ->
            let (Nx.Prim.Operands xs) = Nx.Prim.operands op in
            List.exists (fun (Nx.Prim.Any x) -> reads x) xs
        | Do { c; _ } -> List.exists (fun (V x) -> reads x) (operands c)
      in
      (match eq with
      | Do { c = Emit _; _ } when read -> found := true
      | Do { c; _ } when read && List.exists (fun q -> q.emits) (carried c) ->
          found := true
      | _ -> ());
      (* A capture's parameter may take a slot between two equations'
         results. *)
      if read then begin
        let next = if e + 1 < n then base p.eqns.(e + 1) else p.slots in
        for v = base eq to next - 1 do
          if not param.(v) then tainted.(v) <- true
        done
      end)
    p.eqns;
  !found
