open Tolk

let name u =
  match (Ops.op u, Ops.arg u) with
  | Param, Param { name = Some name; vmin_vmax = Some _; _ } -> Some name
  | Special, String name -> Some name
  | Range, _ -> Some ("r" ^ Ops.range_str u)
  | _ -> None

let is_invalid = function `Invalid -> true | #Dtype.value -> false

(* [Array.exists is_invalid], without the closure it allocates at each call. *)
let has_invalid (a : Dtype.const array) =
  let n = Array.length a and j = ref 0 in
  while !j < n && not (is_invalid (Array.unsafe_get a !j)) do
    incr j
  done;
  !j < n

let zero dt = Dtype.const dt (`Int Bigint.zero)

(* The offset of storage read from its first element. *)
let start : Dtype.const = `Int Bigint.zero
let weak u = List.mem (Ops.dtype u) Dtype.weaks

(* [dt] is one of {!Dtype.ints}, tested without the generic equality of
   [List.mem], which a node's evaluation would pay at each step. *)
let committed_int dt = Dtype.is_int dt && dt <> Dtype.Weak_int

(* [held ~check dt v] is [v] as [dt] holds it: converted, then wrapped to [dt]'s
   width, after [check dt] has seen the exact value. A NaN converted to a float
   keeps its sign and payload as far as [dt] does, as compiled code keeps them;
   [Dtype.const] would make it the one canonical NaN. *)
let held ~check dt (v : Dtype.value) : Dtype.const =
  match v with
  | `Float x when Float.is_nan x && Dtype.is_float dt ->
      (Dtype.truncate dt v :> Dtype.const)
  (* A NaN or an infinity has no integer: [check] sees it, and an integer type
     takes the value a constant of it does ({!Dtype.const}). *)
  | `Float x when (not (Float.is_finite x)) && committed_int dt ->
      check dt v;
      Dtype.const dt v
  (* An integer type wraps: [check] sees the exact integer, which one conversion
     gives for both. *)
  | _ when committed_int dt ->
      let exact = match v with `Int _ -> v | _ -> `Int (Dtype.Value.to_z v) in
      check dt exact;
      (Dtype.truncate dt exact :> Dtype.const)
  | _ -> (
      match Dtype.const dt v with
      | #Dtype.value as e ->
          check dt e;
          (Dtype.truncate dt e :> Dtype.const)
      | `Invalid -> `Invalid)

(* Arithmetic *)

exception Generic

(* [arith op a b] is [Ops.exec_alu ~truncate_output:false op dt [a; b]] for the
   operations that index arithmetic, gates and sums are made of, on two
   integers, two booleans or two floats, computed without exec_alu's dispatch,
   lists and closures, which each step would pay. A division by 0 is 0 and its
   remainder the dividend. A NaN result is left to exec_alu, which chooses its
   bits. Raises [Generic] for any other operation or operands. *)
let arith op (a : Dtype.const) (b : Dtype.const) : Dtype.value =
  match (op, a, b) with
  | Op.Add, `Int a, `Int b -> `Int (Bigint.add a b)
  | Sub, `Int a, `Int b -> `Int (Bigint.sub a b)
  | Mul, `Int a, `Int b -> `Int (Bigint.mul a b)
  | Max, `Int a, `Int b -> `Int (if Bigint.gt b a then b else a)
  | Cmplt, `Int a, `Int b -> `Bool (Bigint.lt a b)
  | Cmpne, `Int a, `Int b -> `Bool (not (Bigint.equal a b))
  | Cmpeq, `Int a, `Int b -> `Bool (Bigint.equal a b)
  | And, `Int a, `Int b -> `Int (Bigint.logand a b)
  | Or, `Int a, `Int b -> `Int (Bigint.logor a b)
  | Xor, `Int a, `Int b -> `Int (Bigint.logxor a b)
  | (Div | Truncdiv), `Int _, `Int b when Bigint.equal b Bigint.zero ->
      `Int Bigint.zero
  | (Mod | Truncmod), `Int a, `Int b when Bigint.equal b Bigint.zero -> `Int a
  | Div, `Int a, `Int b -> `Int (Bigint.floordiv a b)
  | Mod, `Int a, `Int b -> `Int Bigint.(sub a (mul (floordiv a b) b))
  (* The quotient of the magnitudes, with the sign of the exact quotient. *)
  | (Truncdiv | Truncmod), `Int a, `Int b -> (
      let q = Bigint.(floordiv (abs a) (abs b)) in
      let q = if Bigint.sign a * Bigint.sign b < 0 then Bigint.neg q else q in
      match op with Truncdiv -> `Int q | _ -> `Int Bigint.(sub a (mul q b)))
  | And, `Bool a, `Bool b -> `Bool (a && b)
  | Or, `Bool a, `Bool b -> `Bool (a || b)
  | (Xor | Cmpne), `Bool a, `Bool b -> `Bool (a <> b)
  | Cmpeq, `Bool a, `Bool b -> `Bool (a = b)
  | Cmplt, `Float x, `Float y -> `Bool (x < y)
  | Cmpne, `Float x, `Float y -> `Bool (not (x = y))
  | Cmpeq, `Float x, `Float y -> `Bool (x = y)
  | (Add | Sub | Mul | Max), `Float x, `Float y ->
      let r =
        match op with
        | Add -> x +. y
        | Sub -> x -. y
        | Mul -> x *. y
        | _ -> if y > x then y else x
      in
      if Float.is_nan r then raise_notrace Generic else `Float r
  | _ -> raise_notrace Generic

(* How an operation's value takes its type, as {!Tolk.Ops.exec_alu} gives it: an
   integer of a committed integer type wraps ([held]), a weak type or void keeps
   any value, and any other type rounds it ({!Dtype.truncate}). *)
type rounding = Wraps | Keeps | Rounds

let rounding dt =
  if committed_int dt then Wraps
  else if Dtype.equal dt Dtype.Void || Dtype.mem dt Dtype.weaks then Keeps
  else Rounds

(* [rounded ~check rounding dt v] is [v], a value [arith] gives, as [dt] takes
   it. *)
let rounded ~check rounding dt (v : Dtype.value) : Dtype.const =
  match (rounding, v) with
  | Wraps, `Int _ -> held ~check dt v
  | Keeps, _ -> (v :> Dtype.const)
  | _ -> (Dtype.truncate dt v :> Dtype.const)

(* [selected ~check rounding dt v] is the branch [v] that a selection picks, as
   {!Tolk.Ops.exec_alu} gives it at [dt]: a NaN whole. *)
let selected ~check rounding dt (v : Dtype.const) : Dtype.const =
  match v with
  | `Invalid -> `Invalid
  | `Float x when Float.is_nan x && Dtype.is_float dt -> Dtype.const dt v
  | #Dtype.value as v -> rounded ~check rounding dt v

(* A vector load reads a view of its storage. *)
let vector_load u =
  Ops.op u = Op.Load
  && match Ops.src u with v :: _ -> Ops.op v = Op.Shrink | [] -> false

(* [of_stacks known u] is [true] iff [u] is a vector: a stack, a vector load, or
   an elementwise operation, a cast or a bit reinterpretation of one, whose
   scalar operands every lane reads; [known] holds the answers found. [lane
   known memo k u] is the node that computes its lane [k], [memo] holding the
   lanes [k] of the nodes already made. *)
let rec of_stacks known u =
  match Ops.Tbl.find_opt known u with
  | Some b -> b
  | None ->
      let b =
        match Ops.op u with
        | Stack -> true
        | Load -> vector_load u
        | op when Op.Set.mem op Op.Set.alu || op = Cast || op = Bitcast ->
            List.exists (of_stacks known) (Ops.src u)
        | _ -> false
      in
      Ops.Tbl.replace known u b;
      b

let rec lane known memo k u =
  match Ops.Tbl.find_opt memo u with
  | Some l -> l
  | None ->
      let l =
        match Ops.op u with
        | Stack -> (
            match List.nth_opt (Ops.src u) k with
            | Some x when k >= 0 -> x
            | _ ->
                invalid_arg
                  (Printf.sprintf "lane %d is outside a stack of %d" k
                     (List.length (Ops.src u))))
        | Load -> Ops.index u [ Ops.int k ]
        | _ ->
            Ops.replace u
              ~src:
                (List.map
                   (fun s ->
                     if of_stacks known s then lane known memo k s else s)
                   (Ops.src u))
      in
      Ops.Tbl.replace memo u l;
      l

(* Programs *)

(* A graph is evaluated as a program: its nodes numbered once, each with the
   numbers of its sources and what its evaluation needs beyond its node, so that
   evaluating reads arrays, not tables. Named leaves read an environment of
   slots, one per name or range. A clock counts the changes of the environment,
   each slot keeps the time it was last bound, and a node's value is kept with
   the time it was computed: it is reused while none of the slots it reads
   ([deps]) has been bound since, and while the evaluation that computed it
   lasts, which began at its epoch. A value inside a loop that reads only the
   ranges outside it is thus computed once for each binding of those, as
   compiled code hoists it. A lane of stacks adds the nodes it makes when it is
   first read. *)
type program = {
  ids : int Ops.Tbl.t;
  slots : (string, int) Hashtbl.t;
  lanes : (int * int, int) Hashtbl.t;
  lane_nodes : (int, Ops.t Ops.Tbl.t) Hashtbl.t;
  vectors : bool Ops.Tbl.t;
  root : Ops.t;
  mutable vars : (string * Dtype.value) list;
  mutable params : (int * Dtype.value) list;
  mutable buffers : (int * Dtype.value array) list;
  mutable nodes : Ops.t array;
  mutable ops : Op.t array;
  mutable dtypes : Dtype.t array;
  mutable roundings : rounding array;
  mutable srcs : int array array;
  mutable leaves : int array;
  mutable commits : Dtype.t option array array;
  mutable args : Dtype.const array array;
  mutable storage : int option array;
  mutable stacks : bool array;
  mutable selects : bool array;
  mutable deps : int array array;
  mutable values : Dtype.const array;
  mutable stamps : int array;
  mutable count : int;
  mutable env : Dtype.value option array;
  mutable bound_at : int array;
  mutable epoch : int;
  mutable clock : int;
}

let grown a n x =
  let b = Array.make n x in
  Array.blit a 0 b 0 (Array.length a);
  b

let grow p =
  let n = 2 * Array.length p.nodes in
  p.nodes <- grown p.nodes n p.nodes.(0);
  p.ops <- grown p.ops n Op.Noop;
  p.dtypes <- grown p.dtypes n Dtype.Void;
  p.roundings <- grown p.roundings n Keeps;
  p.srcs <- grown p.srcs n [||];
  p.leaves <- grown p.leaves n (-1);
  p.commits <- grown p.commits n [||];
  p.args <- grown p.args n [||];
  p.storage <- grown p.storage n None;
  p.stacks <- grown p.stacks n false;
  p.selects <- grown p.selects n false;
  p.deps <- grown p.deps n [||];
  p.values <- grown p.values n `Invalid;
  p.stamps <- grown p.stamps n (-1)

(* [leaf_slot p u] is the slot of [u]'s name, bound as [vars] binds it. Each
   range has one of its own, as loops may share a name. *)
let leaf_slot p u =
  match name u with
  | None -> -1
  | Some n -> (
      let known =
        if Ops.op u = Op.Range then None else Hashtbl.find_opt p.slots n
      in
      match known with
      | Some slot -> slot
      | None ->
          let slot = Hashtbl.length p.slots in
          Hashtbl.add p.slots n slot;
          if slot = Array.length p.env then (
            p.env <- grown p.env (2 * slot) None;
            p.bound_at <- grown p.bound_at (2 * slot) 0);
          p.env.(slot) <- List.assoc_opt n p.vars;
          slot)

(* The type each operand of [u] commits to as compiled code reads it: a weak
   integer operand of an operation on a committed integer type is committed to
   that type, as Uop_weak commits it, and wraps. A selection's condition is no
   operand, and a shift's count and a power's exponent are numbers, read at no
   width. *)
let commits u =
  let src = Ops.src u in
  let operands =
    match (Ops.op u, src) with Op.Where, _ :: tl -> tl | _ -> src
  in
  let peer =
    List.find_map
      (fun s ->
        let dt = Ops.dtype s in
        if Dtype.is_int dt && not (weak s) then Some dt else None)
      operands
  in
  Array.of_list
    (List.mapi
       (fun i s ->
         match peer with
         | Some dt when weak s && List.memq s operands && not (Ops.is_number u i) ->
             Some dt
         | _ -> None)
       src)

(* The slots that the value of node [i], [u], reads: its own and its sources'.
   Each range of a reduction binds its name in the body and in the ends of inner
   ranges. Its own end still reads the outer binding of that name. *)
let deps p u i srcs =
  let sources srcs acc =
    Array.fold_left (fun acc s -> Array.to_list p.deps.(s) @ acc) acc srcs
  in
  let read =
    match (Ops.op u, Array.to_list srcs) with
    | Reduce, body :: ranges ->
        let bind r inner =
          sources p.srcs.(r) (List.filter (( <> ) p.leaves.(r)) inner)
        in
        List.fold_right bind ranges (Array.to_list p.deps.(body))
    | _ -> sources srcs (if p.leaves.(i) >= 0 then [ p.leaves.(i) ] else [])
  in
  Array.of_list (List.sort_uniq Int.compare read)

(* The slot of [u] if it is storage. The kernel has no order, so storage read
   after other nodes is that storage. *)
let storage_slot u =
  match Ops.arg (Ops.without_after u) with
  | Param { slot; _ } when Shape.max_shape u <> [] -> Some slot
  | _ -> None

let rec add p u =
  match Ops.Tbl.find_opt p.ids u with
  | Some i -> i
  | None ->
      let srcs = Array.of_list (List.map (add p) (Ops.src u)) in
      let i = p.count in
      if i = Array.length p.nodes then grow p;
      p.nodes.(i) <- u;
      p.ops.(i) <- Ops.op u;
      p.dtypes.(i) <- Ops.dtype u;
      p.roundings.(i) <- rounding (Ops.dtype u);
      p.srcs.(i) <- srcs;
      p.leaves.(i) <- leaf_slot p u;
      p.commits.(i) <- commits u;
      p.args.(i) <- Array.make (Array.length srcs) `Invalid;
      p.storage.(i) <- storage_slot u;
      p.stacks.(i) <-
        (match Ops.op u with
        | Stack -> true
        | Load -> vector_load u
        | op when Op.Set.mem op Op.Set.alu || op = Cast || op = Bitcast ->
            Array.exists (fun s -> p.stacks.(s)) srcs
        | _ -> false);
      p.deps.(i) <- deps p u i srcs;
      p.selects.(i) <-
        (match (Ops.op u, Ops.src u) with
        | Where, _ :: operands -> not (List.exists weak operands)
        | _ -> false);
      p.count <- i + 1;
      Ops.Tbl.replace p.ids u i;
      i

let make u =
  let nodes = Ops.toposort ~calls:Enter u in
  let n = List.length nodes + 16 in
  let p =
    {
      ids = Ops.Tbl.create n;
      slots = Hashtbl.create 16;
      lanes = Hashtbl.create 16;
      lane_nodes = Hashtbl.create 16;
      vectors = Ops.Tbl.create 64;
      root = u;
      vars = [];
      params = [];
      buffers = [];
      nodes = Array.make n u;
      ops = Array.make n Op.Noop;
      dtypes = Array.make n Dtype.Void;
      roundings = Array.make n Keeps;
      srcs = Array.make n [||];
      leaves = Array.make n (-1);
      commits = Array.make n [||];
      args = Array.make n [||];
      storage = Array.make n None;
      stacks = Array.make n false;
      selects = Array.make n false;
      deps = Array.make n [||];
      values = Array.make n `Invalid;
      stamps = Array.make n (-1);
      count = 0;
      env = Array.make 16 None;
      bound_at = Array.make 16 0;
      epoch = 0;
      clock = 0;
    }
  in
  List.iter (fun u -> ignore (add p u)) nodes;
  p

(* The program of the graph last evaluated on this domain, kept: a graph
   evaluated at many bindings in turn, as a law over its inputs evaluates it, is
   numbered once. *)
let last = Domain.DLS.new_key (fun () -> None)

(* [program ~vars ~params ~buffers u] is the program of [u] with its leaves
   bound by [vars], in an evaluation of its own. *)
let program ~vars ~params ~buffers u =
  let p =
    match Domain.DLS.get last with
    | Some p when p.root == u -> p
    | _ ->
        let p = make u in
        Domain.DLS.set last (Some p);
        p
  in
  p.vars <- vars;
  p.params <- params;
  p.buffers <- buffers;
  Hashtbl.iter (fun n slot -> p.env.(slot) <- List.assoc_opt n vars) p.slots;
  p.clock <- p.clock + 1;
  p.epoch <- p.clock;
  p

let lane_of p vector k =
  match Hashtbl.find_opt p.lanes (vector, k) with
  | Some i -> i
  | None ->
      let memo =
        match Hashtbl.find_opt p.lane_nodes k with
        | Some memo -> memo
        | None ->
            let memo = Ops.Tbl.create 64 in
            Hashtbl.replace p.lane_nodes k memo;
            memo
      in
      let i = add p (lane p.vectors memo k p.nodes.(vector)) in
      Hashtbl.replace p.lanes (vector, k) i;
      i

let leaf p i =
  let u = p.nodes.(i) in
  match (p.env.(p.leaves.(i)), Ops.arg u) with
  | Some v, _ -> v
  | None, Param { bound = Some v; _ } -> v
  | None, _ ->
      invalid_arg
        (Printf.sprintf "%s has no value"
           (Option.value (name u) ~default:"a leaf"))

(* [alu ~check op dt operands] is {!Tolk.Ops.exec_alu}'s [op] of [operands] at
   [dt], a committed integer [held]. *)
let alu ~check op dt operands =
  let operands = Array.to_list operands in
  if not (committed_int dt) then Ops.exec_alu op dt operands
  else
    match Ops.exec_alu ~truncate_output:false op dt operands with
    | `Int _ as v -> held ~check dt v
    | _ -> Ops.exec_alu op dt operands

(* [general ~check p i operands] computes the node [i] from the values of its
   sources as compiled code reads them, [check] seeing each value that an
   operation, a cast or a commitment gives a type before it is wrapped to it. *)
let general ~check p i (operands : Dtype.const array) =
  let u = p.nodes.(i) and dt = p.dtypes.(i) in
  match (p.ops.(i), Ops.arg u, operands) with
  | Const, Const c, [||] -> c
  | (Param | Range | Special), _, _ when p.leaves.(i) >= 0 ->
      (leaf p i :> Dtype.const)
  | Param, Param { slot; _ }, _ when Shape.max_shape u = [] -> (
      match List.assoc_opt slot p.params with
      | Some v -> (v :> Dtype.const)
      | None -> invalid_arg (Printf.sprintf "parameter %d has no value" slot))
  | Load, _, src when Array.length src > 0 -> src.(0)
  | Where, _, [| `Invalid; _; _ |] -> `Invalid
  | Where, _, [| `Bool c; x; y |] when p.selects.(i) -> if c then x else y
  | Where, _, [| `Bool c; x; y |] ->
      selected ~check p.roundings.(i) dt (if c then x else y)
  | op, _, src when op <> Op.Where && has_invalid src -> `Invalid
  | Cast, _, [| v |] when Dtype.equal p.dtypes.(p.srcs.(i).(0)) dt -> v
  | Cast, _, [| #Dtype.value as v |] -> held ~check dt v
  | Bitcast, _, [| #Dtype.value as v |] ->
      (Dtype.bitcast p.dtypes.(p.srcs.(i).(0)) dt v :> Dtype.const)
  (* A count at or past a committed type's width leaves no bit to overflow. *)
  | ((Shl | Shr) as op), _, [| _; `Int n |]
    when committed_int dt && Bigint.geq n (Bigint.of_int (Dtype.bitsize dt)) ->
      Ops.exec_alu op dt (Array.to_list operands)
  (* A power at a committed type past a width's worth of products is computed
     in the type's bits. Its exact value, which may not fit in memory, is past
     the type for any base but 0, 1 and -1. *)
  | Pow, _, [| (`Int _ | `Bool _) as b; `Int n |]
    when committed_int dt && Bigint.geq n (Bigint.of_int (Dtype.bitsize dt)) ->
      if Bigint.gt (Bigint.abs (Dtype.Value.to_z (b :> Dtype.value))) Bigint.one
      then check dt (`Int (Bigint.shift_left Bigint.one (Dtype.bitsize dt)));
      Ops.exec_alu Pow dt (Array.to_list operands)
  (* An operation's value is exec_alu's, which keeps a negation's or a
     selection's NaN whole. At a committed integer type [check] first sees the
     exact value, which one computation gives before it wraps. *)
  | op, _, src when Op.Set.mem op Op.Set.alu -> alu ~check op dt src
  | op, _, _ -> invalid_arg (Format.asprintf "cannot evaluate %a" Op.pp op)

(* [node ~check p i operands] is [general ~check p i operands], an operation of
   two operands first tried as [arith], which most steps compute. *)
let node ~check p i (operands : Dtype.const array) =
  match operands with
  | [| a; b |] -> (
      match arith p.ops.(i) a b with
      | v -> rounded ~check p.roundings.(i) p.dtypes.(i) v
      | exception Generic -> general ~check p i operands)
  | _ -> general ~check p i operands

(* [elements buffers slot] is the storage [buffers] gives [slot]. *)
let rec elements buffers slot =
  match buffers with
  | (s, elements) :: _ when Int.equal s slot -> elements
  | _ :: buffers -> elements buffers slot
  | [] -> invalid_arg (Printf.sprintf "buffer %d has no elements" slot)

(* [slot_of p i] is the slot of node [i], storage. *)
let slot_of p i =
  match p.storage.(i) with
  | Some slot -> slot
  | None -> invalid_arg "cannot access a node that is not storage"

(* [bind p slot v] binds [slot] to [v], at a time of its own. *)
let bind p slot v =
  p.env.(slot) <- v;
  p.clock <- p.clock + 1;
  p.bound_at.(slot) <- p.clock

(* [fresh p i] is [true] iff the value kept for node [i] was computed in this
   evaluation and none of the slots it reads has been bound since. *)
let[@inline] fresh p i =
  let stamp = p.stamps.(i) in
  stamp >= p.epoch
  &&
  let deps = p.deps.(i) and bound_at = p.bound_at in
  let n = Array.length deps and j = ref 0 in
  while
    !j < n && Array.unsafe_get bound_at (Array.unsafe_get deps !j) <= stamp
  do
    incr j
  done;
  !j = n

(* [over ~check p ranges f acc] folds [f] over the bindings of the environment
   extended by each value of [ranges], the last varying fastest, each range's
   end evaluated under the binding of those before it. The environment is
   restored after, a binding again. *)
let rec over :
    'a.
    check:(Dtype.t -> Dtype.value -> unit) ->
    program ->
    int list ->
    ('a -> 'a) ->
    'a ->
    'a =
 fun ~check p ranges f acc ->
  match ranges with
  | [] -> f acc
  | r :: rs -> (
      if p.ops.(r) <> Op.Range then
        invalid_arg "cannot evaluate a loop over a node that is not a range";
      match value ~check p p.srcs.(r).(0) with
      | `Int n when Bigint.sign n <= 0 -> acc
      | `Int n ->
          let slot = p.leaves.(r) in
          let saved = p.env.(slot) in
          let acc = ref acc in
          for k = 0 to Bigint.to_int n - 1 do
            bind p slot (Some (`Int (Bigint.of_int k)));
            acc := over ~check p rs f !acc
          done;
          bind p slot saved;
          !acc
      | _ -> invalid_arg "a range's end is not an integer")

(* A reduction and an index evaluate their sources themselves: a reduction at
   each value of its ranges, an index without reading its storage. *)
and value ~check p i =
  if fresh p i then p.values.(i)
  else
    let v =
      match p.ops.(i) with
      | Reduce -> reduction ~check p i
      | Index -> read ~check p i
      | Load when Array.length p.srcs.(i) = 3 -> gated_load ~check p i
      (* A define's source is its size, not a value. *)
      | Param | Buffer | Alloc -> node ~check p i [||]
      (* An after is the value of its first source; the others only order it. *)
      | After -> value ~check p p.srcs.(i).(0)
      | _ -> node ~check p i (operands ~check p i)
    in
    p.values.(i) <- v;
    p.stamps.(i) <- p.clock;
    v

(* [operands ~check p i] is the values of the sources of [i], each committed to
   the type [commits] gives it, in the array kept for them: [i] is no source of
   itself, so its evaluation is over before it is filled again. *)
and operands ~check p i =
  let src = p.srcs.(i) and commits = p.commits.(i) and args = p.args.(i) in
  for j = 0 to Array.length src - 1 do
    let v =
      match (commits.(j), value ~check p src.(j)) with
      | Some dt, (`Int _ as v) -> held ~check dt v
      | _, v -> v
    in
    (* A source kept from the last evaluation is not stored again. *)
    if v != args.(j) then args.(j) <- v
  done;
  args

(* The index of a gated load is read only where its gate holds. *)
and gated_load ~check p i =
  match p.srcs.(i) with
  | [| index; alternative; gate |] -> (
      match value ~check p gate with
      | `Bool true -> value ~check p index
      | `Bool false -> value ~check p alternative
      | `Invalid -> `Invalid
      | _ -> invalid_arg "a load's gate is not a boolean")
  | _ -> invalid_arg "a gated load has an index, an alternative and a gate"

and reduction ~check p i =
  let red = p.nodes.(i) in
  let op =
    match Ops.arg red with
    | Reduce { op; num_axes = 0 } -> op
    | _ -> invalid_arg "cannot evaluate a reduction of axes"
  in
  let dt = Ops.dtype red in
  let body, ranges =
    match Array.to_list p.srcs.(i) with
    | v :: rs -> (v, rs)
    | [] -> invalid_arg "a reduction has no value"
  in
  let combine (acc : Dtype.const) =
    match (acc, value ~check p body) with
    | (#Dtype.value as acc), (#Dtype.value as v) -> (
        match arith op acc v with
        | v -> held ~check dt v
        | exception Generic -> (
            match Ops.exec_alu ~truncate_output:false op dt [ acc; v ] with
            | #Dtype.value as v -> held ~check dt v
            | `Invalid -> `Invalid))
    | _ -> `Invalid
  in
  over ~check p ranges combine (Ops.identity_element op dt)

and read ~check p i =
  match p.srcs.(i) with
  | [| vector; ix |]
    when p.stacks.(vector) && not (vector_load p.nodes.(vector)) -> (
      match value ~check p ix with
      | `Int k -> value ~check p (lane_of p vector (Bigint.to_int k))
      | `Invalid -> `Invalid
      | _ -> invalid_arg "a lane is not an integer")
  | [| load; ix |]
    when vector_load p.nodes.(load) && Array.length p.srcs.(load) = 3 -> (
      (* A lane of a gated vector load is its alternative's where the gate does
         not hold. *)
      match (value ~check p p.srcs.(load).(2), value ~check p ix) with
      | `Bool true, _ -> element ~check p i load ix
      | `Bool false, `Int k ->
          let alternative = p.srcs.(load).(1) in
          if p.stacks.(alternative) then
            value ~check p (lane_of p alternative (Bigint.to_int k))
          else value ~check p alternative
      | `Invalid, _ | _, `Invalid -> `Invalid
      | _ -> invalid_arg "a gated vector load's gate is not a boolean")
  | [| storage; ix |] -> element ~check p i storage ix
  | _ -> invalid_arg "cannot evaluate an index by more than one index"

(* A lane of a vector load reads its element past the vector's offset. *)
and element ~check p i storage ix =
  let storage, offset, length =
    match (Ops.op p.nodes.(storage), p.srcs.(storage)) with
    | Load, ([| vector |] | [| vector; _; _ |])
      when Ops.op p.nodes.(vector) = Op.Shrink -> (
        match p.srcs.(vector) with
        | [| storage; offset; length |] ->
            (storage, value ~check p offset, Some p.nodes.(length))
        | _ -> invalid_arg "a vector load has a storage, an offset and a length"
        )
    | _ -> (storage, start, None)
  in
  let slot = slot_of p storage in
  let elements = elements p.buffers slot in
  (* Compiled code gates a read at an invalid index, which then reads zero. *)
  match (offset, value ~check p ix) with
  | `Invalid, _ | _, `Invalid -> zero p.dtypes.(i)
  | `Int o, `Int k -> (
      (match length with
      | Some n when not Bigint.(geq k zero && lt k (Shape.to_z n)) ->
          invalid_arg
            (Format.asprintf "lane %a is outside a vector of %a" Bigint.pp_print
               k Bigint.pp_print (Shape.to_z n))
      | _ -> ());
      match Bigint.add o k with
      | e when Bigint.(geq e zero && lt e (of_int (Array.length elements))) ->
          (elements.(Bigint.to_int e) :> Dtype.const)
      | e ->
          invalid_arg
            (Format.asprintf "index %a is outside buffer %d" Bigint.pp_print e
               slot))
  | _ -> invalid_arg "an index is not an integer"

let fold ~check ~vars ~params ~buffers u =
  let p = program ~vars ~params ~buffers u in
  value ~check p (Ops.Tbl.find p.ids u)

let eval ?(vars = []) ?(params = []) ?(buffers = []) u =
  fold ~check:(fun _ _ -> ()) ~vars ~params ~buffers u

let eval_over ~buffers ranges u =
  let check _ _ = () in
  (* An index can ignore a range, as on a broadcast axis. *)
  let p = program ~vars:[] ~params:[] ~buffers (Ops.sink (u :: ranges)) in
  let id = Ops.Tbl.find p.ids in
  let i = id u in
  let read acc = value ~check p i :: acc in
  List.rev (over ~check p (List.map id ranges) read [])

exception Overflow

let overflows ?(vars = []) ?(params = []) ?(buffers = []) u =
  let check dt (v : Dtype.value) =
    match v with
    | `Int z when Dtype.is_int dt && dt <> Dtype.Weak_int ->
        let lo, hi = Dtypes.int_bounds dt in
        if Bigint.lt z lo || Bigint.gt z hi then raise Overflow
    (* a NaN or an infinity has no value at an integer type *)
    | `Float x when committed_int dt && not (Float.is_finite x) ->
        raise Overflow
    | _ -> ()
  in
  match fold ~check ~vars ~params ~buffers u with
  | _ -> false
  | exception Overflow -> true

(* Kernels *)

(* [-0.] and [0.] are different writes: the element takes one or the other.
   Every NaN is one value, since the bits of a computed NaN depend on the
   host. *)
let compare_value v0 v1 =
  match (Dtype.Value.compare v0 v1, v0, v1) with
  | 0, `Float x, `Float y when x = 0. ->
      Bool.compare (Float.sign_bit y) (Float.sign_bit x)
  | c, _, _ -> c

let compare_write (s0, i0, v0) (s1, i1, v1) =
  match Int.compare s0 s1 with
  | 0 -> ( match Int.compare i0 i1 with 0 -> compare_value v0 v1 | c -> c)
  | c -> c

let writes ?(vars = []) ?(params = []) ?(buffers = []) u =
  let check _ _ = () in
  let p = program ~vars ~params ~buffers u in
  let value = value ~check p and id = Ops.Tbl.find p.ids in
  let store s =
    let dst, value_node, gate =
      match Ops.src s with
      | [ dst; value ] -> (dst, value, None)
      | [ dst; value; gate ] -> (dst, value, Some (id gate))
      | _ -> invalid_arg "a store has a destination, a value and a gate"
    in
    (* A store through a vector writes each lane of a vector past the offset. *)
    let slot, index, lanes =
      match (Ops.op dst, Ops.src dst) with
      | Index, [ storage; index ] ->
          (slot_of p (id storage), id index, [ id value_node ])
      | Shrink, [ storage; offset; length ]
        when of_stacks p.vectors value_node
             && Bigint.equal (Shape.to_z length)
                  (Bigint.of_int (Shape.max_numel value_node)) ->
          let n = Bigint.to_int (Shape.to_z length) in
          ( slot_of p (id storage),
            id offset,
            List.init n (fun k -> lane_of p (id value_node) k) )
      | Shrink, _ ->
          invalid_arg "a store through a vector stores a vector of its length"
      | _ -> invalid_arg "cannot evaluate a store through more than one index"
    in
    let inside = Ops.ranges s in
    let ranges =
      List.filter_map
        (fun n ->
          if Ops.op n = Op.Range && Ops.Nodes.mem n inside then Some (id n)
          else None)
        (Ops.toposort ~calls:Enter s)
    in
    let stated =
      match Ops.arg (Ops.buf_uop dst) with
      | Param { vmin_vmax = Some (lo, hi); _ } ->
          fun v -> Dtype.Value.(lo <= v && v <= hi)
      | _ -> fun _ -> true
    in
    let write acc =
      let opened =
        match gate with
        | None -> true
        | Some g -> Dtype.equal_const (value g) (`Bool true)
      in
      match value index with
      | `Int i when opened ->
          let write (k, acc) lane =
            match value lane with
            | #Dtype.value as v when not (stated v) ->
                invalid_arg "a store leaves the bounds that its storage states"
            | #Dtype.value as v -> (k + 1, (slot, Bigint.to_int i + k, v) :: acc)
            | `Invalid -> (k + 1, acc)
          in
          snd (List.fold_left write (0, acc) lanes)
      | _ -> acc
    in
    over ~check p ranges write []
  in
  let stores =
    List.filter
      (fun n -> Ops.op n = Op.Store)
      (Array.to_list (Array.sub p.nodes 0 p.count))
  in
  List.sort_uniq compare_write (List.concat_map store stores)

let run ~buffers u =
  let memory = List.map (fun (slot, a) -> (slot, Array.copy a)) buffers in
  let write (slot, i, v) = (List.assoc slot memory).(i) <- v in
  let replace = Ops.substitute ~calls:Skip ~pass:Fixed_point in
  (* [u] with the values it reads in no loop left to run. *)
  let settle u =
    let nodes = Ops.toposort ~calls:Skip u in
    let addresses =
      List.filter_map
        (fun u ->
          match Ops.op u with
          | Op.Store | Load -> Some (Ops.nth u 0)
          | _ -> None)
        nodes
    in
    let is_read u =
      match Ops.op u with
      | Op.Index -> not (List.memq u addresses)
      | Load | Reduce -> true
      | _ -> false
    in
    let is_ordered u =
      List.exists (fun u -> Ops.op u = Op.After) (Ops.toposort ~calls:Skip u)
    in
    let number u = Shape.const_like u (eval ~buffers:memory u) in
    let value u =
      if
        is_read u && Ops.Nodes.cardinal (Ops.ranges u) = 0 && not (is_ordered u)
      then
        match Shape.max_shape u with
        | [ n ] ->
            let lane k = number (Ops.index u [ Ops.int k ]) in
            Some (u, Shape.stack (List.init n lane))
        | _ -> Some (u, number u)
      else None
    in
    replace u (List.filter_map value nodes)
  in
  let ran = Ops.Tbl.create 16 in
  (* What [u] waits for, itself or by what it reads. *)
  let rec awaited u =
    match Ops.op u with
    | Op.After ->
        let x, deps = Ops.with_deps u in
        deps @ awaited x
    | _ -> List.concat_map awaited (Ops.src u)
  in
  (* [u] without the effects it waits for, which have run. *)
  let alone u =
    let bare u =
      if Ops.op u = Op.After then Some (u, Ops.without_after u) else None
    in
    replace u (List.filter_map bare (Ops.toposort ~calls:Skip u))
  in
  let rec perform u =
    run_effect u;
    Ops.Tbl.replace ran u ()
  and perform_once u =
    (* A store waits for a trip of a loop too: its range, or the value that
       replaced it. *)
    let is_effect = Dtype.equal (Ops.dtype u) Dtype.Void in
    if is_effect && not (Ops.Tbl.mem ran u) then perform u
  and run_effect u =
    match (Ops.op u, Ops.src u) with
    | Store, _ ->
        List.iter perform_once (awaited u);
        List.iter write (writes ~buffers:memory (alone u))
    | Sink, effects -> List.iter perform_once effects
    | After, _ :: effects when Ops.is_group u ->
        (* A turn of the group runs each of its effects anew. *)
        List.iter (Ops.Tbl.remove ran) effects;
        List.iter perform_once effects
    | End, body :: ranges ->
        let is_loop r = Ops.axis_type r <> Ops.Axis_type.Upcast in
        ranges |> List.filter is_loop
        |> List.sort Ops.compare_range_arg
        |> loops body
    | _ -> invalid_arg "cannot run an effect that is no store, end or group"
  and loops body = function
    | [] -> perform body
    | r :: inner ->
        let trips =
          match eval (Ops.nth r 0) with
          | `Int n -> Bigint.to_int n
          | _ -> invalid_arg "a loop's end is not an integer"
        in
        for i = 0 to trips - 1 do
          let at = Shape.const_like r (`Int (Bigint.of_int i)) in
          loops (settle (Ops.at_trip body [ (r, at) ])) inner
        done
  in
  perform (settle u);
  memory
