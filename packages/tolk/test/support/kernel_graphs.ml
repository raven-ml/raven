open Tolk

let fail fmt = Format.kasprintf invalid_arg fmt

(* Storage: whether it is call-local, its slot and type, and its number of
   elements. *)
let rec storage_of u =
  match (Ops.op u, Ops.arg u) with
  | Op.After, _ -> storage_of (Ops.nth u 0)
  | (Param | Extern | Buffer | Alloc), Param p when p.addrspace <> Alu ->
      Some (Ops.op u = Alloc, p, Shape.max_numel u)
  | _ -> None

(* A view of storage, in a schedule: the storage and the element its run
   starts at, for a run of elements of the storage's own type. *)
let view_of a =
  match Prepare.contiguous_view a with
  | Some (b, offset) when Dtype.equal (Ops.dtype a) (Ops.dtype b) -> (
      match (storage_of b, offset) with
      | Some _, Int n -> Some (b, n)
      | _ -> None)
  | _ -> None

let same (s0, (p0 : Ops.param_arg), _) (s1, (p1 : Ops.param_arg), _) =
  s0 = s1 && p0.slot = p1.slot

let untouched dtype : Dtype.value =
  if Dtype.is_float dtype then `Float Float.nan
  else if Dtype.equal dtype Bool then `Bool false
  else Dtype.min dtype

(* A state of storage: its elements, the indices written to reach it, the
   kernels that wrote them, each once (a state after a kernel the state under it
   already follows is that state), and the nodes that name it or a state it
   follows, its own first. A join names the state of its first source. *)
type state = {
  values : Dtype.value array;
  written : int list;
  applied : Ops.t list;
  chain : Ops.t list;
}

(* Whether [s] is [t] or follows it. *)
let follows s t = s == t || List.memq (List.hd t.chain) s.chain
let is_kernel_call u = Ops.op u = Call && Ops.op (Ops.nth u 0) = Sink

let initial buffers (scratch, (p : Ops.param_arg), size) =
  let given = if scratch then None else List.assoc_opt p.slot buffers in
  match given with
  | Some a -> Array.copy a
  | None -> Array.make size (untouched p.dtype)

(* [kernel_writes ~vars ~params values_of call] is what the kernel [call] calls
   writes, each storage argument [a] holding [values_of a], each variable its
   value, bound or in [vars], and each scalar parameter or extern the value
   [params] gives its slot. *)
let kernel_writes ~vars ~params:enclosing values_of call =
  let bind (buffers, params) (k, a) =
    match (storage_of a, Ops.arg a) with
    | Some _, _ -> ((k, values_of a) :: buffers, params)
    | None, _ when Option.is_some (view_of a) -> ((k, values_of a) :: buffers, params)
    | None, Param { bound = Some v; _ } -> (buffers, (k, v) :: params)
    | None, Param { name = Some n; _ } when List.mem_assoc n vars ->
        (buffers, (k, List.assoc n vars) :: params)
    | None, Param { slot; _ } when List.mem_assoc slot enclosing ->
        (buffers, (k, List.assoc slot enclosing) :: params)
    | None, _ when Ops.op a <> Param && Ops.op a <> Extern -> (
        match Shape.ssimplify a with
        | Int n -> (buffers, (k, Dtype.Value.of_int n) :: params)
        | Sym _ -> fail "a call's argument is a %a of no value" Op.pp (Ops.op a))
    | None, _ ->
        fail
          "a call's argument is a %a, neither storage nor a scalar of a value"
          Op.pp (Ops.op a)
  in
  let buffers, params =
    List.fold_left bind ([], [])
      (List.mapi (fun k a -> (k, a)) (List.tl (Ops.src call)))
  in
  Interpreter.writes ~vars ~params:(params @ enclosing) ~buffers
    (Ops.nth call 0)

let sorted_writes written =
  Hashtbl.fold (fun (s, i) v acc -> (s, i, v) :: acc) written []
  |> List.sort (fun (s0, i0, _) (s1, i1, _) -> compare (s0, i0) (s1, i1))

let writes ?(vars = []) ?(params = []) ?(buffers = []) sink =
  let initial u st =
    { values = initial buffers st; written = []; applied = []; chain = [ u ] }
  in
  let states = Ops.Tbl.create 16 and results = Ops.Tbl.create 16 in
  let rec state u =
    match Ops.Tbl.find_opt states u with
    | Some s -> s
    | None ->
        let st =
          match storage_of u with
          | Some st -> st
          | None ->
              fail "a call's argument is a %a, not storage" Op.pp (Ops.op u)
        in
        let s =
          if Ops.is_join u then state (Ops.nth u 0)
          else if Ops.op u = After then
            let s =
              List.fold_left (apply st)
                (state (Ops.nth u 0))
                (List.tl (Ops.src u))
            in
            { s with chain = u :: s.chain }
          else initial u st
        in
        Ops.Tbl.replace states u s;
        s
  (* [apply st s dep] is the state [dep] leaves storage [st] in, from [s]. A
     state of other storage listed orders, and writes nothing. *)
  and apply st s dep =
    if Ops.op dep = After || List.memq dep s.applied then s
    else if not (is_kernel_call dep) then
      fail "a state lists a %a, neither a call of a kernel nor a state" Op.pp
        (Ops.op dep)
    else
      let args = List.tl (Ops.src dep) in
      let values = Array.copy s.values and written = ref s.written in
      List.iter
        (fun (k, i, v) ->
          match storage_of (List.nth args k) with
          | Some st' when same st st' ->
              values.(i) <- v;
              written := i :: !written
          | _ -> ())
        (run dep);
      { s with values; written = !written; applied = dep :: s.applied }
  and run call =
    match Ops.Tbl.find_opt results call with
    | Some w -> w
    | None ->
        let w = kernel_writes ~vars ~params (fun a -> (state a).values) call in
        Ops.Tbl.replace results call w;
        w
  in
  (* Of the states the sink names of each memory, those no other follows. Two of
     them agree on each element both wrote, so their writes join. *)
  let latest = Hashtbl.create 16 in
  List.iter
    (fun u ->
      match storage_of u with
      | Some (false, p, _) ->
          let s = state u in
          let kept =
            Option.value (Hashtbl.find_opt latest p.slot) ~default:[]
          in
          if not (List.exists (fun t -> follows t s) kept) then
            Hashtbl.replace latest p.slot
              (s :: List.filter (fun t -> not (follows s t)) kept)
      | Some (true, _, _) | None -> ())
    (Ops.src sink);
  let final = Hashtbl.create 64 in
  let join slot s i =
    let v = s.values.(i) in
    match Hashtbl.find_opt final (slot, i) with
    | Some w when Dtype.Value.compare v w <> 0 ->
        fail
          "the sink names two states of memory %d, neither after the other, \
           that differ at element %d"
          slot i
    | _ -> Hashtbl.replace final (slot, i) v
  in
  Hashtbl.iter
    (fun slot states ->
      List.iter (fun s -> List.iter (join slot s) s.written) states)
    latest;
  sorted_writes final

let linear_writes ?(vars = []) ?(params = []) ?(buffers = []) linear =
  let memory = Hashtbl.create 16 and written = Hashtbl.create 64 in
  (* An argument is storage, or a run of it from an element on. *)
  let run a =
    match storage_of a with
    | Some _ -> (a, 0)
    | None -> Option.get (view_of a)
  in
  let storage a = Option.get (storage_of (fst (run a))) in
  let memory_of a =
    let ((scratch, p, _) as st) = storage a in
    match Hashtbl.find_opt memory (scratch, p.slot) with
    | Some v -> v
    | None ->
        let v = initial buffers st in
        Hashtbl.replace memory (scratch, p.slot) v;
        v
  in
  let values_of a =
    match storage_of a with
    | Some _ -> memory_of a
    | None -> Array.sub (memory_of a) (snd (run a)) (Shape.max_numel a)
  in
  let writes_of call =
    if not (is_kernel_call call) then
      fail "a schedule's call is a call of a %a, not a kernel" Op.pp
        (Ops.op (Ops.nth call 0));
    let args = List.tl (Ops.src call) in
    List.map
      (fun (k, i, v) -> (List.nth args k, i, v))
      (kernel_writes ~vars ~params values_of call)
  in
  let apply (a, i, v) =
    let i = i + snd (run a) in
    (memory_of a).(i) <- v;
    match storage a with
    | false, p, _ -> Hashtbl.replace written (p.slot, i) v
    | true, _, _ -> ()
  in
  (* A launch's members run at once: each reads memory as the launch found
     it. *)
  let run call =
    if Ops.op call = Call && Shape.is_launch (Ops.nth call 0) then
      List.iter apply
        (List.concat_map writes_of (Shape.launch_members call))
    else List.iter apply (writes_of call)
  in
  (* A loop runs its body once a trip, its range replaced by the trip. *)
  let rec entry trips u =
    match Ops.op u with
    | End ->
        let body = Ops.nth u 0 in
        let entries =
          if Ops.op body = Linear then Ops.src body else [ body ]
        in
        let rec loop trips = function
          | [] -> List.iter (entry trips) entries
          | r :: rest ->
              let n = Bigint.to_int (Shape.to_z (Ops.nth r 0)) in
              for k = 0 to n - 1 do
                loop ((r, Ops.int k) :: trips) rest
              done
        in
        loop trips (List.tl (Ops.src u))
    | _ -> run (Ops.substitute ~calls:Skip ~pass:Fixed_point u trips)
  in
  List.iter (entry []) (Ops.src linear);
  sorted_writes written
