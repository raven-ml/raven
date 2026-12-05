(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Program
module D = Nx.Dtype
module L = Nx_array.Layout
module Move = Nx_array.Move
module P = Nx_kernel.Prog

(* Fills *)

(* [x], an element of [dt], as the float parts of a complex number: exact for a
   float, and for an integer below 2{^53} in magnitude, which covers every
   integer a dtype of 32 bits or fewer holds. *)
let parts : type v s. (v, s) D.t -> v -> float * float =
 fun dt x ->
  match dt with
  | Float64 -> (x, 0.)
  | Float32 -> (x, 0.)
  | Float16 -> (x, 0.)
  | Bfloat16 -> (x, 0.)
  | Float8_e4m3fn -> (x, 0.)
  | Float8_e5m2 -> (x, 0.)
  | Float4_e2m1fn -> (x, 0.)
  | Int64 -> (Int64.to_float x, 0.)
  | Uint64 ->
      ((Int64.to_float x +. if Int64.compare x 0L < 0 then 0x1p64 else 0.), 0.)
  | Int32 -> (Int32.to_float x, 0.)
  | Uint32 ->
      ((Int32.to_float x +. if Int32.compare x 0l < 0 then 0x1p32 else 0.), 0.)
  | Int16 -> (Float.of_int x, 0.)
  | Uint16 -> (Float.of_int x, 0.)
  | Int8 -> (Float.of_int x, 0.)
  | Uint8 -> (Float.of_int x, 0.)
  | Int4 -> (Float.of_int x, 0.)
  | Uint4 -> (Float.of_int x, 0.)
  | Complex128 -> (x.re, x.im)
  | Complex64 -> (x.re, x.im)
  | Bool -> ((if x then 1. else 0.), 0.)
  | Bit -> ((if x then 1. else 0.), 0.)

(* The element of [n] that a cast to [w] takes to [x], bit for bit, if one is:
   [x]'s parts stored into [n] and read back the same. None for a NaN, whose
   payload a cast need not keep. So [0.1] has none at bfloat16, [infinity] none
   at float8_e4m3fn, which saturates, [300] none at int8 and [-0.] none at an
   integer dtype. *)
let narrow_fill (type v s w r) (w : (w, r) D.t) (x : w) (n : (v, s) D.t) :
    v option =
  let re, im = parts w x in
  let y = D.of_float n re in
  let y : v =
    match D.kind n with
    | Complex -> { y with im = (D.of_float n im).re }
    | _ -> y
  in
  let re', im' = parts n y in
  let same a b = Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b) in
  if Float.is_nan re || Float.is_nan im || not (same re re' && same im im') then
    None
  else Some y

(* Equations *)

let same_dtype (D.Any a) (D.Any b) = D.equal a b

(* The operand of [op] and [op]'s dtype, where [op] is a cast that widens it, at
   its shape. *)
let widened (type r) (op : r Nx.Prim.t) =
  match op with
  | Map { layout; prog; outs = [ w ]; loads; at = None }
    when Iarray.length loads = 1 -> (
      match (Iarray.get loads 0, P.single prog) with
      | Plain x, Some (Op1 (Cast, _, 0))
        when Lower_arith.widens (D.Any (Nx.dtype x)) (D.Any w)
             && Nx.shape x = Iarray.to_array (L.shape layout) ->
          Some (V x, D.Any w)
      | _ -> None)
  | _ -> None

(* The cast of [x] to [w]. *)
let cast (type v s w r d) (w : (w, r) D.t) (x : (v, s, d) Nx.t) :
    ((w, r, d) Nx.t * unit) Nx.Prim.t =
  let ins = Iarray.of_list [ D.Any (Nx.dtype x) ] in
  Map
    {
      layout = L.contiguous (Iarray.of_array (Nx.shape x));
      prog = P.of_node ~ins (Op1 (Cast, D.Any w, 0));
      outs = [ w ];
      loads = Iarray.of_list [ Nx.Prim.Plain x ];
      at = None;
    }

(* Whether the region [rs] holds each element of a value of shape [s], in either
   direction along each axis. *)
let covers s (rs : Move.range iarray) =
  Iarray.for_all2
    (fun n (r : Move.range) -> r.count = n && (n <= 1 || Int.abs r.step = 1))
    s rs

(* The pieces of an assembly of shape [s] that hold an element, from the last
   that covers the value on, and whether one covers it. *)
let visible s pieces =
  let holds (rs, _) = Iarray.for_all (fun (r : Move.range) -> r.count > 0) rs in
  let rec from = function
    | [] -> None
    | (rs, _) :: rest as l -> (
        match from rest with
        | Some _ as found -> found
        | None -> if covers s rs then Some l else None)
  in
  let pieces = List.filter holds pieces in
  match from pieces with Some l -> (l, true) | None -> (pieces, false)

(* Rebuilding a program *)

(* A program made from [p]: its equations so far, newest first, its next free
   variable, and the value each of [p]'s variables is read as, where it is read
   as another. *)
type build = {
  p : Program.t;
  mutable eqns : eqn list;
  mutable next : int;
  renamed : value option array;
}

let build p =
  { p; eqns = []; next = p.slots; renamed = Array.make p.slots None }

let slot (p : Program.t) (V x) =
  match Nx.Prim.payload p.owner x with Some (Var n) -> n | _ -> -1

let var b v = slot b.p v

let rename b =
  {
    f =
      (fun (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t ->
        match var b (V x) with
        | n when n >= 0 && n < Array.length b.renamed -> (
            match b.renamed.(n) with Some w -> like x w | None -> x)
        | _ -> x);
  }

let push b eqn = b.eqns <- eqn :: b.eqns

(* The result of [op], one value, issued as a new equation of [b]. *)
let emit (type r) b ~by (op : r Nx.Prim.t) =
  let base = b.next in
  let first = ref None in
  let r =
    Nx.Prim.results ~by
      (fun k f -> Nx.Prim.traced b.p.owner f (Var (base + k)))
      op
  in
  Nx.Prim.iter_results
    (fun y ->
      if Option.is_none !first then first := Some (V y);
      b.next <- b.next + 1)
    op r;
  push b (Op { by; op; base });
  Option.get !first

let widen b (D.Any w) (V x) = emit b ~by:"Nx.cast" (cast w x)

let finish b ~outputs =
  Program.make ~owner:b.p.owner ~params:b.p.params (List.rev b.eqns) ~outputs
    ~adds:b.p.adds ~slots:b.next

(* Narrow chains *)

(* How a variable narrows: its narrower and wider dtypes, the variables its
   narrow value places, none where the variable starts a chain, and how that
   value is made once theirs are. *)
type narrowing = {
  narrow : D.any;
  wide : D.any;
  reads : int list;
  make : unit -> value;
}

(* A placement rebuilt at a narrower dtype, given the narrower fill where it
   fills an element. *)
type rebuild = { at : 'v 's. ('v, 's) D.t -> 'v option -> value }

(* The constructs whose results a call of their own computes. *)
let alone = function
  | Remat { differentiated = true; _ } -> true
  | Scan { stop = Some { rows = Some Taken; _ }; _ } -> false
  | Scan _ -> true
  | _ -> false

(* The operands a construct's call takes as parameters, which its programs take
   from [first] on, and the construct over others in their place. *)
type passed = {
  values : value array;
  first : int;
  over : value array -> construct;
}

(* A scan's rows and captures, after its step's carry; a switch's captures; a
   differentiated remat's arguments. None for every other construct, which the
   program computes inline. *)
let passed = function
  | Scan s ->
      let nx = Array.length s.xs in
      Some
        {
          values = Array.append s.xs s.captures;
          first = Array.length s.init;
          over =
            (fun vs ->
              Scan
                {
                  s with
                  xs = Array.sub vs 0 nx;
                  captures = Array.sub vs nx (Array.length s.captures);
                });
        }
  | Switch s ->
      Some
        {
          values = s.captures;
          first = 0;
          over = (fun vs -> Switch { s with captures = vs });
        }
  | Remat r when r.differentiated ->
      Some
        {
          values = r.args;
          first = 0;
          over = (fun vs -> Remat { r with args = vs });
        }
  | _ -> None

(* The parameters of [c]'s call it passes narrow, where [ins] gives them a
   narrower dtype. *)
let narrowly c ins =
  match passed c with
  | Some p ->
      List.filteri (fun j _ -> Option.is_some ins.(j)) (Array.to_list p.values)
  | None -> []

(* Whether each variable of [p] keeps its type, where the construct that carries
   [p] takes each output [offered] holds of narrow when it ends a narrow chain:
   [p] returns it at an output not offered and at none offered, directly or
   through copies and reshapes. *)
let kept (p : Program.t) ~offered =
  let returned sel =
    let r = Array.make p.slots false in
    let pass v =
      match slot p v with n when n >= 0 -> r.(n) <- true | _ -> ()
    in
    Array.iteri (fun i v -> if sel i then pass v) p.outputs;
    for i = Array.length p.eqns - 1 downto 0 do
      match p.eqns.(i) with
      | Op { op = Copy x; base; _ } when r.(base) -> pass (V x)
      | Op { op = Move (Reshape _, x); base; _ } when r.(base) -> pass (V x)
      | Op _ | Do _ -> ()
    done;
    r
  in
  let typed = returned (fun i -> not (offered i)) in
  let taken = returned offered in
  Array.map2 (fun t n -> t && not n) typed taken

let typed p = kept p ~offered:(fun _ -> false)

(* The value each variable of [q] is read as, where something reads it. *)
let seen (q : Program.t) =
  let seen = Array.make q.slots None in
  let see v =
    match slot q v with
    | n when n >= 0 && Option.is_none seen.(n) -> seen.(n) <- Some v
    | _ -> ()
  in
  let see_operand : 'v 's 'd. int -> ('v, 's, 'd) Nx.t -> unit =
   fun _ x -> see (V x)
  in
  Array.iter
    (function
      | Op { op; _ } -> Nx.Prim.iteri see_operand op
      | Do { c; _ } -> List.iter see (Program.operands c))
    q.eqns;
  Array.iter see q.outputs;
  seen

(* Whether [op] binds the variable at its base: a check, whose result is [()],
   binds none, and the next equation's result may sit there. *)
let binds (type r) (op : r Nx.Prim.t) =
  match op with Check _ -> false | _ -> true

(* The variable [n] of [p] at the dtype [nd], in the form [v] has otherwise. *)
let retyped (p : Program.t) (D.Any nd) n (V x) =
  let f = Nx.Prim.form x in
  V (Nx.Prim.traced p.owner { f with Nx.Prim.dtype = nd } (Var n))

(* [chained q ~params ~offered] is [q] with each parameter [k] that [params k]
   gives a narrower dtype bound at it, each construct narrowed ({!construct}),
   and each output [offered] holds of that ends a narrow chain computed narrow;
   and which outputs are. A construct passes each parameter of its call
   ({!passed}) that ends a narrow chain narrow, where it keeps no type in [q]
   ({!kept}). It is [q] where nothing narrows. *)
let rec chained (q : Program.t) ~params ~offered =
  let b = build q in
  let var = var b and m = rename b in
  let narrowings = Array.make q.slots None in
  let narrowed = Array.make q.slots None in
  let narrowing_of v =
    match var v with n when n >= 0 -> narrowings.(n) | _ -> None
  in
  let narrow_of v = Option.get narrowed.(var v) in
  let start narrow wide y =
    Some { narrow; wide; reads = []; make = (fun () -> y) }
  in
  let typed = lazy (kept q ~offered) in
  let keeps v =
    match var v with n when n >= 0 -> (Lazy.force typed).(n) | _ -> false
  in
  (* A placement of the variables [from] over [fill], where some element is none
     of theirs: narrow where each of [from] narrows to one dtype that holds
     [fill] exactly. *)
  let placed (type w s) ?fill (wide : (w, s) D.t) from r =
    match List.map narrowing_of from with
    | Some l :: _ as ls
      when List.for_all
             (function
               | Some l' -> same_dtype l.narrow l'.narrow | None -> false)
             ls ->
        let (D.Any nd) = l.narrow in
        let fill =
          match fill with
          | None -> Some None
          | Some f -> Option.map Option.some (narrow_fill wide f nd)
        in
        Option.map
          (fun fill ->
            {
              narrow = l.narrow;
              wide = D.Any wide;
              reads = List.map var from;
              make = (fun () -> r.at nd fill);
            })
          fill
    | _ -> None
  in
  let narrowing (type r) ~by (op : r Nx.Prim.t) =
    match (widened op, op) with
    | Some (V x, wide), _ -> start (D.Any (Nx.dtype x)) wide (V (m.f x))
    | None, Copy x ->
        let at _ _ =
          let (V xn) = narrow_of (V x) in
          emit b ~by (Copy xn)
        in
        placed (Nx.dtype x) [ V x ] { at }
    | None, Move (mv, x) ->
        let at _ _ =
          let (V xn) = narrow_of (V x) in
          emit b ~by (Move (mv, xn))
        in
        placed (Nx.dtype x) [ V x ] { at }
    | None, Assemble { dtype; shape; fill; pieces } ->
        let pieces, covered = visible shape pieces in
        let at (type v s) (nd : (v, s) D.t) (fill : v option) =
          let piece (rs, p) =
            let set = Nx.Placement.devices (Nx.placement p) in
            (rs, Program.cast nd set (narrow_of (V p)))
          in
          let fill = Option.value fill ~default:(D.zero nd) in
          emit b ~by
            (Assemble
               { dtype = nd; shape; fill; pieces = List.map piece pieces })
        in
        let fill = if covered then None else Some fill in
        placed ?fill dtype (List.map (fun (_, p) -> V p) pieces) { at }
    | None, _ -> None
  in
  (* The parameters bound narrow, each where [q] reads it. *)
  let bound =
    let seen = lazy (seen q) in
    List.filter_map
      (fun k ->
        let n = q.params.(k) in
        match params k with
        | None -> None
        | Some nd ->
            Option.map
              (fun (V x as v) ->
                narrowings.(n) <-
                  start nd (D.Any (Nx.dtype x)) (retyped q nd n v);
                n)
              (Lazy.force seen).(n))
      (List.init (Array.length q.params) Fun.id)
  in
  (* Each construct that changes: narrowed, with the operands it reads narrow;
     its results computed narrow start chains. *)
  let constructs =
    Array.map
      (function
        | Op { by; op; base } ->
            if binds op then narrowings.(base) <- narrowing ~by op;
            None
        | Do { c; base } ->
            let ins =
              match passed c with
              | None -> [||]
              | Some p ->
                  Array.map
                    (fun v ->
                      match narrowing_of v with
                      | Some l when not (keeps v) -> Some l.narrow
                      | _ -> None)
                    p.values
            in
            let c', rs =
              construct c ~ins ~kept:(fun r -> (Lazy.force typed).(base + r))
            in
            if rs <> [] then begin
              let wide = forms c and narrow = forms c' in
              List.iter
                (fun r ->
                  let (F n) = narrow.(r) in
                  let (F w) = wide.(r) in
                  let y = Nx.Prim.traced q.owner n (Var (base + r)) in
                  narrowings.(base + r) <-
                    start (D.Any n.dtype) (D.Any w.dtype) (V y))
                rs
            end;
            if c' == c && not (Array.exists Option.is_some ins) then None
            else Some (ins, c', rs))
      q.eqns
  in
  let narrows =
    Array.mapi
      (fun i v -> offered i && Option.is_some (narrowing_of v))
      q.outputs
  in
  if
    bound = []
    && (not (Array.exists Fun.id narrows))
    && Array.for_all Option.is_none constructs
  then (q, narrows)
  else
    let narrow i =
      match (q.eqns.(i), constructs.(i)) with
      | Do { c; _ }, Some (ins, _, _) -> narrowly c ins
      | _ -> []
    in
    (* The chains' variables: from each output computed narrow and each operand
       read narrow, through the placements. *)
    let marked = Array.make q.slots false in
    let rec mark n =
      if n >= 0 && not marked.(n) then begin
        marked.(n) <- true;
        Option.iter (fun l -> List.iter mark l.reads) narrowings.(n)
      end
    in
    Array.iteri (fun i v -> if narrows.(i) then mark (var v)) q.outputs;
    Array.iteri (fun i _ -> List.iter (fun v -> mark (var v)) (narrow i)) q.eqns;
    let placement n =
      marked.(n)
      && match narrowings.(n) with Some l -> l.reads <> [] | None -> false
    in
    (* How many readers outside the chains' placements read each variable at its
       type: equations, constructs and the outputs not narrowed. *)
    let read = Array.make q.slots 0 in
    let count d v =
      match var v with n when n >= 0 -> read.(n) <- read.(n) + d | _ -> ()
    in
    let see_operand : 'v 's 'd. int -> ('v, 's, 'd) Nx.t -> unit =
     fun _ x -> count 1 (V x)
    in
    Array.iteri
      (fun i -> function
        | Op { op; base; _ } when binds op && placement base -> ()
        | Op { op; _ } -> Nx.Prim.iteri see_operand op
        | Do { c; _ } ->
            List.iter (count 1) (Program.operands c);
            List.iter (count (-1)) (narrow i))
      q.eqns;
    Array.iteri (fun i v -> if not narrows.(i) then count 1 v) q.outputs;
    (* A start or a placement computed narrow, and where something reads it at
       its type, the cast that widens it, which that reader reads. *)
    let make n =
      let l = Option.get narrowings.(n) in
      let y = l.make () in
      narrowed.(n) <- Some y;
      if read.(n) > 0 then b.renamed.(n) <- Some (widen b l.wide y)
    in
    List.iter make bound;
    Array.iteri
      (fun i eqn ->
        match (eqn, constructs.(i)) with
        | Op { op; base; _ }, _ when binds op && marked.(base) -> make base
        | Op { by; op; base }, _ ->
            push b (Op { by; op = Nx.Prim.map m.f op; base })
        | Do { c; base }, None -> push b (Do { c = map_operands m c; base })
        | Do { c; base }, Some (ins, c', rs) ->
            let c' = map_operands m c' in
            let c' =
              match (passed c, passed c') with
              | Some p, Some p' ->
                  p'.over
                    (Array.mapi
                       (fun j v ->
                         if Option.is_some ins.(j) then narrow_of p.values.(j)
                         else v)
                       p'.values)
              | _ -> c'
            in
            push b (Do { c = c'; base });
            List.iter (fun r -> make (base + r)) rs)
      q.eqns;
    let outputs =
      Array.mapi
        (fun i (V y as v) -> if narrows.(i) then narrow_of v else V (m.f y))
        q.outputs
    in
    (finish b ~outputs, narrows)

(* [construct c ~ins ~kept] is [c] with each program it carries narrowed: each
   parameter of its call ({!passed}) that [ins] gives a narrower dtype is bound
   at it, and each result [kept] does not hold is computed narrow where its
   program can, a remat's results that are not sums and a scan's stacked
   outputs; and those results. It is [c] where nothing narrows. *)
and construct c ~ins ~kept =
  let first = match passed c with Some p -> p.first | None -> 0 in
  let params k =
    let j = k - first in
    if j >= 0 && j < Array.length ins then ins.(j) else None
  in
  let results narrows k =
    List.filter_map
      (fun i -> if narrows.(i) then Some (k i) else None)
      (List.init (Array.length narrows) Fun.id)
  in
  let no _ = false in
  match c with
  | Remat r ->
      let no = Array.length r.body.outputs - Array.length r.body.adds in
      let offered i = i < no && not (kept i) in
      let body, narrows = chained r.body ~params ~offered in
      if body == r.body then (c, [])
      else (Remat { r with body }, results narrows Fun.id)
  | Scan s ->
      let nc = Array.length s.init and na = Array.length s.step.adds in
      let ny = Array.length s.step.outputs - nc - na in
      let nk = match s.stop with Some { rows = Some _; _ } -> 1 | _ -> 0 in
      (* Output [o] of the step is the scan's result [o + nk]. *)
      let offered o =
        alone c && o >= nc && o < nc + ny && not (kept (o + nk))
      in
      let step, narrows = chained s.step ~params ~offered in
      if step == s.step then (c, [])
      else (Scan { s with step }, results narrows (fun o -> o + nk))
  | Switch s ->
      let branches =
        Array.map (fun q -> fst (chained q ~params ~offered:no)) s.branches
      in
      if Array.for_all2 ( == ) branches s.branches then (c, [])
      else (Switch { s with branches }, [])
  | c -> (carrying c, [])

(* [c] with each program it carries narrowed, [c] where none changes. *)
and carrying c =
  let narrowed q =
    fst (chained q ~params:(fun _ -> None) ~offered:(fun _ -> false))
  in
  let qs = List.map (fun q -> (q, narrowed q)) (carried c) in
  if List.for_all (fun (q, q') -> q == q') qs then c
  else
    map_programs
      (fun q ->
        match List.assq_opt q qs with Some q' -> q' | None -> narrowed q)
      c

(* A program with no loop of its own anywhere narrows nothing, as a gradient
   function that returns its gradients: it is [p]. *)
let program (p : Program.t) =
  if not (holds (fun c -> Option.is_some (passed c)) p) then p
  else fst (chained p ~params:(fun _ -> None) ~offered:(fun _ -> false))
