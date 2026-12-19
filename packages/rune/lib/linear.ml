(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Program
module P = Nx_kernel.Prog
module D = Nx_array.Dtype
module L = Nx_array.Layout
module Move = Nx_array.Move
module Prim = Nx.Prim

type t = {
  name : string;
  tape : Program.t;
  ins : int;
  captures : value array;
  outs : int option array;
  fn : bool;
      (** Whether the tape is a function traced as it is ({!trace}), not a
          derivative. *)
}

let tangible x = Scalar.tangible (D.Any (Nx.dtype x))

let refused ~name what =
  invalid_arg
    (Printf.sprintf
       "%s: a custom_jvp tangent map applies %s to a tangent; a tangent map \
        must be linear in its tangents"
       name what)

(* A tape of [f] over [forms]. An iterate whose stop reads the tape's variables
   is the function's own on a function's tape, and on a derivative's a tangent
   map's, as only a custom_jvp tangent map's code reads tangents. *)
let taped ?entry ~name ~fn forms f =
  try Trace.trace ?entry Tape ~name forms f
  with Trace.Stop_reads ->
    if fn then
      invalid_arg (name ^ ": an iterate's stop reads the function's argument")
    else refused ~name "an iterate's stop"

(* Linearize *)

let linearize ~name xs f =
  let forms =
    Array.of_list
      (List.filter_map
         (fun (V x as v) -> if tangible x then Some (form v) else None)
         (Array.to_list xs))
  in
  let primals = ref [||] and outs = ref [||] in
  let tape, captures =
    taped ~name ~fn:false forms (fun ts ->
        let tape =
          if Array.length ts = 0 then None
          else
            let (V t) = ts.(0) in
            Nx.Prim.owner t
        in
        Jvp.run ~name ?tape (fun i ->
            let next = ref 0 in
            let seed (V x as v) =
              if not (tangible x) then v
              else begin
                let t = ts.(!next) in
                incr next;
                V (Jvp.seed i x (like x t))
              end
            in
            let ys = f (Array.map seed xs) in
            (* [i] is named as the entry point, whose function returned [ys]. *)
            primals :=
              Array.map
                (fun (V y) ->
                  Program.returned ~by:(Nx.Prim.named i) i y;
                  V (Jvp.primal i y))
                ys;
            let tangents = ref [] and k = ref 0 in
            outs :=
              Array.map
                (fun (V y) ->
                  match Jvp.tangent_of i y with
                  | None -> None
                  | Some t ->
                      tangents := V t :: !tangents;
                      incr k;
                      Some (!k - 1))
                ys;
            Array.of_list (List.rev !tangents)))
  in
  ( !primals,
    { name; tape; ins = Array.length forms; captures; outs = !outs; fn = false }
  )

(* [f] traced over stand-ins of [xs]: linear in them where it is linear. *)
let traced ?entry ~fn ~name xs f =
  let tape, captures = taped ?entry ~name ~fn (Array.map form xs) f in
  let outs = Array.init (Array.length tape.outputs) Option.some in
  { name; tape; ins = Array.length xs; captures; outs; fn }

let trace ~name xs f = traced ~entry:true ~fn:true ~name xs f
let trace_tangents ~name xs f = traced ~fn:false ~name xs f

let apply l ts =
  if Array.length ts <> l.ins then
    invalid_arg
      (Printf.sprintf "%s: %d tangents for %d parameters" l.name
         (Array.length ts) l.ins);
  let out = eval l.tape (Array.append ts l.captures) in
  Array.map (Option.map (fun j -> out.(j))) l.outs

(* Brands

   A cotangent is held as a value of any brand and read back at the brand of the
   values it meets, which lie on its set. *)

(* [x] at [r]'s brand. *)
let rebrand (type v s w t d e) (r : (w, t, e) Nx.t) (x : (v, s, d) Nx.t) :
    (v, s, e) Nx.t =
  let set = Nx.Placement.devices (Nx.placement r) in
  match Prim.coerce (Nx.dtype x) set x with
  | Some y -> y
  | None ->
      invalid_arg
        (Format.asprintf "Rune: a cotangent on %a meets a value on %a"
           Nx.Placement.pp (Nx.placement x) Nx.Placement.pp (Nx.placement r))

(* [x] at [dt]. *)
let with_dtype (type v s w t e) (dt : (v, s) D.t) (x : (w, t, e) Nx.t) :
    (v, s, e) Nx.t =
  match D.equal_witness (Nx.dtype x) dt with
  | Some Type.Equal -> x
  | None ->
      invalid_arg
        (Format.asprintf "Rune: a %a cotangent where %a was expected"
           Nx.pp_dtype (Nx.dtype x) Nx.pp_dtype dt)

(* The value whose brand [vs] meet at: the first. *)
let reference = function [] -> invalid_arg "Rune: no value" | v :: _ -> v

(* A contribution, and whether it is memory of its own in C order. *)
type ct = { v : value; fresh : bool }

let fresh v = { v; fresh = true }
let held v = { v; fresh = false }

let sum a b =
  match reference [ a.v; b.v ] with
  | V r ->
      let (V x) = a.v in
      let (V y) = b.v in
      fresh (V (Nx.add (rebrand r x) (with_dtype (Nx.dtype x) (rebrand r y))))

(* A variable's running cotangent ({!walk}): a whole value, or the variable
   and pieces of it, each a region, a [Slice] of its shape by ranges, and the
   region's cotangent, latest first, each over those before it. *)
type running =
  | Whole of ct
  | Pieces of value * (Move.range iarray * value) list

(* Placements

   A variable's cotangent lies at its primal's placement. [ps] holds each
   variable's primal once one of its contributions lies elsewhere, and is empty
   until then: where every contribution lies at its primal's placement, as on
   one device, so do their sums, and the walk only compares placements. *)

let is_cut p = not Nx.Placement.(equal (closed (uncut p)) p)

(* Where a cotangent of [x] lies: at [x]'s placement, whole where [x] is a
   sum, whose cotangent each device's term reads alike. *)
let ct_placement x = Nx.Placement.closed (Nx.placement x)

(* Whether [p] is a sum's. *)
let is_sum p = not (Nx.Placement.equal p (Nx.Placement.closed p))

(* The cotangent of [x] that is zero. *)
let ct_zeros x = Nx.zeros_at (ct_placement x) (Nx.dtype x) (Nx.shape x)

(* Whether two contributions are cut apart or lie on two sets, so that each is
   placed at its primal's before they are added. *)
let apart a c =
  let (V x) = a.v in
  let (V y) = c.v in
  let p = Nx.placement x and q = Nx.placement y in
  (not Nx.Placement.(equal (closed (uncut p)) (closed (uncut q))))
  || (is_cut p && is_cut q && not (Nx.Placement.equal p q))

(* [ps] holding [x] as variable [n]'s primal, of [slots] variables. *)
let mark ps ~slots n x =
  let ps = if Array.length ps = 0 then Array.make slots None else ps in
  if Option.is_none ps.(n) then ps.(n) <- Some (V x);
  ps

let primal_at ps n = if Array.length ps = 0 then None else ps.(n)

(* [c] at the placement of [primal], where that is known. *)
let at_primal ~name primal c =
  match (primal, c.v) with
  | Some (V x), V w
    when not (Nx.Placement.equal (ct_placement x) (Nx.placement w)) ->
      held (V (Prim.eval ~by:name (Place (ct_placement x, w))))
  | _ -> c

(* Variable [n]'s cotangent in [acc] at its primal's placement, where its
   pieces lie already. *)
let settle ~name ps acc n =
  match (primal_at ps n, acc.(n)) with
  | (Some _ as x), Some (Whole c) ->
      let c' = at_primal ~name x c in
      if c' != c then acc.(n) <- Some (Whole c')
  | _ -> ()

let rec out_dtypes : type d r. (d, r) Prim.outs -> D.any list = function
  | [] -> []
  | dt :: rest -> D.Any dt :: out_dtypes rest

(* Transposes *)

(* What a rule reads: whether an operand is linear, a constant operand's value,
   and where a contribution goes. *)
type env = {
  name : string;
  lin : 'v 's 'd. ('v, 's, 'd) Nx.t -> bool;
  const : 'v 's 'd. ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t;
  give : 'v 's 'd. ('v, 's, 'd) Nx.t -> ct -> unit;
  give_pieces :
    'v 's 'd. ('v, 's, 'd) Nx.t -> (Move.range iarray * value) list -> unit;
      (** Pieces of a contribution in pairwise disjoint regions, at the
          operand's cotangent's placement, each region whole along each axis it
          cuts. *)
  broadcast : 'v 's 'd. ('v, 's, 'd) Nx.t -> (int iarray * value) option;
      (** The shape and the linear operand of the broadcast that makes a
          variable, where it repeats its operand and the variable is read
          once: that read's contribution is then its cotangent. *)
  fn : bool;
}

(* Only a custom_jvp tangent map puts on a derivative's tape an operation that
   is not linear in its tangents; on a function's, the function does. *)
let nonlinear env what =
  if env.fn then
    invalid_arg
      (Printf.sprintf "%s: %s is not linear in the function's argument" env.name
         what)
  else refused ~name:env.name what

let shape_of layout = Iarray.to_array (L.shape layout)

let load_lin env : 'd Prim.load -> bool = function
  | Plain x -> env.lin x
  | Padded { x; _ } -> env.lin x

let load_value env : 'd Prim.load -> value = function
  | Plain x -> V (env.const x)
  | Padded { x; _ } -> V (env.const x)

(* [env.broadcast] of a load, none for a padded one. *)
let load_broadcast env : 'd Prim.load -> _ = function
  | Plain x -> env.broadcast x
  | Padded _ -> None

(* The axes of a broadcast to [b] that repeat its operand, of shape [s]. *)
let repeated b s =
  let lead = Iarray.length b - Array.length s in
  List.filter
    (fun a -> Iarray.get b a <> 1 && (a < lead || s.(a - lead) = 1))
    (List.init (Iarray.length b) Fun.id)

(* The sums along [axes], distinct and in order, of [prog]'s first output over
   [loads] in [layout], at [dt]. *)
let reduced ~by layout prog loads axes dt =
  fst
    (Prim.eval ~by
       (Reduce
          {
            layout;
            axes = Iarray.of_list axes;
            prog;
            reductions = [ Monoid (Sum, 0, dt) ];
            loads;
            at = None;
          }))

(* [w] summed along [axes], which are distinct and in order. *)
let summed ~by axes w =
  let layout = L.contiguous (Iarray.of_array (Nx.shape w)) in
  let dt = Nx.dtype w in
  reduced ~by layout (P.identity dt) [| Plain w |] axes dt

(* [y] at shape [s], itself where it has that shape. *)
let reshaped s y = if Nx.shape y = s then y else Nx.reshape s y

(* The contribution to [x] of its broadcast to [b], whose cotangent [sum axes]
   gives summed over the [axes] that repeat [x], at [b]'s shape without them,
   and whether that is memory of its own. The sum lies where its axes lie in
   the broadcast, each summed one kept of one element, which keeps its cut, the
   operand's axes last; a cut one of them leaves through a transpose that puts
   the leading axes last, since a reshape pairs axes of one element from the
   front: [1; n] cut along axis 1 is [n] cut along axis 0. *)
let give_summed env x b sum =
  let s = Nx.shape x and r = Iarray.length b in
  let axes = repeated b s and lead = r - Array.length s in
  let V y, own = sum axes in
  let kept a =
    if List.mem a axes then -1
    else a - List.length (List.filter (( > ) a) axes)
  in
  let y =
    if axes = [] then y
    else Prim.eval ~by:env.name (Move (Permute (Iarray.init r kept), y))
  in
  let rec lifted p k =
    if k = 0 then p else lifted (Nx.Placement.with_leading_axis p) (k - 1)
  in
  let p = lifted (ct_placement x) lead in
  let here = Nx.Placement.equal (Nx.placement y) p in
  let y = if here then rebrand x y else Prim.eval ~by:env.name (Place (p, y)) in
  let y =
    if lead = 0 || not (is_cut p) then y
    else
      let last a = if a < r - lead then a + lead else a - (r - lead) in
      Nx.transpose ~axes:(List.init r last) y
  in
  env.give x { v = V (reshaped s y); fresh = own && here }

(* [tp] with its outputs [ks] alone, of its [n]. *)
let outputs (tp : P.t) ks n =
  if List.length ks = n then tp
  else
    P.v ~ins:tp.ins tp.nodes
      ~outs:(Iarray.of_list (List.map (Iarray.get tp.outs) ks))

(* A constant load at [r]'s brand. *)
let load_at env r : 'd Prim.load -> 'e Prim.load = function
  | Plain x -> Plain (rebrand r (env.const x))
  | Padded { x; fill; pad } -> Padded { x = rebrand r (env.const x); fill; pad }

(* A loop's transpose: the linear loads whose contribution is a cotangent as it
   stands, each with it; the program of the other contributions, the constant
   loads it reads and the linear ones that receive one, by position. *)
type plan = {
  given : (int * int) array;
  tp : P.t option;
  constants : int array;
  received : int array;
}

let transpose_plan prog linear cts =
  let given, tp, received = Scalar.transpose prog ~linear ~cts in
  {
    given = Array.of_list given;
    tp;
    constants = Scalar.positions (Array.map not linear);
    received = Scalar.positions received;
  }

(* Plans by the program, its linear loads and each cotangent's output and dtype,
   as a code. *)
let transposes = Memo.create ()
let code (k, D.Any dt) = (k lsl 8) lor D.code dt
let codes cts = Array.map code cts

let rec same_from codes cts k =
  k = Array.length codes
  || (codes.(k) = code cts.(k) && same_from codes cts (k + 1))

let same_codes codes cts =
  Array.length codes = Array.length cts && same_from codes cts 0

let make_transpose (k : Memo.key) cts =
  transpose_plan k.prog (Memo.operands k) cts

let transposed env prog linear cts =
  let n = Array.length linear in
  try
    if not (Memo.fits n) then transpose_plan prog linear cts
    else
      let mask = ref 0 in
      for j = n - 1 downto 0 do
        mask := (!mask lsl 1) lor Bool.to_int linear.(j)
      done;
      Memo.find transposes prog !mask ~same:same_codes ~codes
        ~make:make_transpose cts
  with Scalar.Nonlinear k -> nonlinear env k

(* Loops *)

(* The transpose of a loop over [loads] whose outputs [k] receive the cotangents
   [cts], each of the loop's shape: the cotangents given as they stand, then one
   map over the constant loads and the cotangents, each of its results a
   contribution to a linear load, a padded one's folded back to its value's
   shape. *)
let sweep (type d) env layout prog (loads : d Prim.load iarray) cts =
  let n = Iarray.length loads in
  let linear = Array.init n (fun j -> load_lin env (Iarray.get loads j)) in
  let spec (k, dt, V _) = (k, dt) in
  let plan = transposed env prog linear (Array.map spec cts) in
  let give ct l (Prim.Any y) =
    match l with
    | Prim.Plain x -> env.give x (ct (V y))
    | Padded { x; pad; _ } ->
        let shape = Iarray.of_array (Nx.shape x) in
        let y = Prim.eval ~by:env.name (Fold { shape; pad; x = y }) in
        env.give x (fresh (V y))
  in
  (* A loop, which makes no closure: most maps are given none. *)
  for m = 0 to Array.length plan.given - 1 do
    let j, i = plan.given.(m) in
    let _, _, V c = cts.(i) in
    give held (Iarray.get loads j) (Prim.Any c)
  done;
  match plan with
  | { tp = None; _ } -> ()
  | { tp = Some tp; constants; received; _ } -> (
      (* The constants and the cotangents meet at the first one's brand. *)
      let first =
        if Array.length constants > 0 then
          load_value env (Iarray.get loads constants.(0))
        else
          let _, _, c = cts.(0) in
          c
      in
      match first with
      | V r -> (
          let nc = Array.length constants in
          let loads' =
            Iarray.init
              (nc + Array.length cts)
              (fun i ->
                if i < nc then load_at env r (Iarray.get loads constants.(i))
                else
                  let _, _, V c = cts.(i - nc) in
                  Prim.Plain (rebrand r c))
          in
          (* A contribution to a load that a broadcast makes is summed in the
             loop over the axes that repeat the broadcast's operand and given
             to that operand: the terms the broadcast's transpose would sum, in
             its order, and no loop of the broadcast's shape stored. *)
          let rest = ref [] and n = Array.length received in
          for k = n - 1 downto 0 do
            match load_broadcast env (Iarray.get loads received.(k)) with
            | Some (b, V w) ->
                let prog = outputs tp [ k ] n and dt = Nx.dtype w in
                give_summed env w b (fun axes ->
                    (V (reduced ~by:env.name layout prog loads' axes dt), true))
            | None -> rest := k :: !rest
          done;
          let map ks outs =
            let prog = outputs tp ks n in
            Prim.Map { layout; prog; outs; loads = loads'; at = None }
          in
          match !rest with
          | [] -> ()
          | [ k ] -> (
              (* One contribution, the common case, without a list. *)
              match Iarray.get loads received.(k) with
              | Prim.Plain x as l ->
                  let y, () =
                    Prim.eval ~by:env.name (map [ k ] [ Nx.dtype x ])
                  in
                  give fresh l (Prim.Any y)
              | Padded { x; _ } as l ->
                  let y, () =
                    Prim.eval ~by:env.name (map [ k ] [ Nx.dtype x ])
                  in
                  give fresh l (Prim.Any y))
          | ks ->
              let outs =
                Array.of_list
                  (List.map (fun k -> Iarray.get loads received.(k)) ks)
              in
              let dts =
                Array.to_list
                  (Array.map
                     (function
                       | Prim.Plain x -> D.Any (Nx.dtype x)
                       | Padded { x; _ } -> D.Any (Nx.dtype x))
                     outs)
              in
              let (Prim.Outputs (o, read)) = Prim.outputs dts in
              let ys = read (Prim.eval ~by:env.name (map ks o)) in
              List.iteri (fun k y -> give fresh outs.(k) y) ys))

(* A reduction's cotangent over the loop, along the reduced axes broadcast. *)
let spread layout axes (V c) =
  let loop = shape_of layout in
  let kept = Array.mapi (fun a e -> if Iarray.mem a axes then 1 else e) loop in
  V (Nx.broadcast_to loop (Nx.reshape kept c))

(* The cotangents of a reduction's outputs, from those of its results [cts pos]:
   a sum's spread, a mean's divided by the count first. *)
let reduce_cts (type d r) env layout axes (rs : (d, r) Prim.reductions) cts =
  let loop = shape_of layout in
  let n = Iarray.fold_left (fun n a -> n * loop.(a)) 1 axes in
  let rec go : type r. (d, r) Prim.reductions -> int -> _ list =
   fun rs pos ->
    match rs with
    | [] -> []
    | Monoid (Sum, k, dt) :: rest -> (
        let rest = go rest (pos + 1) in
        match cts pos with
        | None -> rest
        | Some c -> (k, D.Any dt, spread layout axes c) :: rest)
    | Moments (k, dt) :: rest -> (
        if Option.is_some (cts (pos + 1)) then nonlinear env "a variance";
        let rest = go rest (pos + 2) in
        match cts pos with
        | None -> rest
        | Some (V c) ->
            (* Divided in the carrier of [c]'s dtype, which counts more terms
               than a narrow float holds, and rounded once. *)
            let cd = Nx.dtype c in
            let (D.Any w) = Nx_kernel.carrier (D.Any cd) in
            let count = D.of_float w (Float.of_int n) in
            let mean = Nx.cast cd (Nx.div_s (Nx.cast w c) count) in
            (k, D.Any dt, spread layout axes (V mean)) :: rest)
    | Monoid (Prod, _, _) :: rest -> skip "a product" rest pos 1
    | Monoid ((Max | Min), _, _) :: rest -> skip "an extreme" rest pos 1
    | Logsumexp _ :: rest -> skip "a log-sum-exp" rest pos 1
    | Arg _ :: rest -> skip "an extreme" rest pos 2
  and skip : type r. string -> (d, r) Prim.reductions -> int -> int -> _ =
   fun what rest pos n ->
    if Option.is_some (cts pos) then nonlinear env what;
    go rest (pos + n)
  in
  go rs 0

(* The additive identity that keeps every sign. *)
let neg_zero (type v s) (dt : (v, s) D.t) : v =
  match D.kind dt with
  | Float -> -0.
  | Complex -> { Complex.re = -0.; im = -0. }
  | Signed | Unsigned | Boolean -> D.zero dt

(* The sums of [w]'s elements from each index on, along [axis]: a scan of the
   axis reversed, carried from [-0.], so that a sum of one term is that term,
   sign of zero included. *)
let from_each (type v s e) ~by ~axis (w : (v, s, e) Nx.t) : (v, s, e) Nx.t =
  let dt = Nx.dtype w in
  let reversed = Nx.flip ~axes:[ axis ] w in
  let shape = Nx.shape reversed in
  let one = Array.mapi (fun a d -> if a = axis then 1 else d) shape in
  let (D.Any c) = Nx_kernel.carrier (D.Any dt) in
  let here = Nx.beside w in
  let carry = Nx.full_at here c one (neg_zero c) in
  let r =
    Prim.eval ~by
      (Scan
         {
           layout = L.contiguous (Iarray.of_array shape);
           axis;
           prog = P.identity dt;
           reduction = Monoid (Sum, 0, dt);
           loads = [| Plain reversed |];
           carry = Some (Any carry);
           at = None;
         })
  in
  Nx.flip ~axes:[ axis ] r

let scan_rule (type d r) env layout axis prog
    (reduction : (d, r) Prim.reduction) (loads : d Prim.load iarray)
    (carry : d Prim.any option) cts =
  let running k dt w =
    let r = from_each ~by:env.name ~axis w in
    sweep env layout prog loads [| (k, dt, V r) |];
    r
  in
  match reduction with
  | Monoid (Sum, k, dt) ->
      Option.iter
        (fun (V w) ->
          let r = running k (D.Any dt) w in
          (* The carry is a term of every element along the axis: its cotangent
             is the first slice's. *)
          Option.iter
            (fun (Prim.Any c) ->
              if env.lin c && Nx.dim axis r > 0 then
                let first =
                  Nx.slice
                    (List.init (Nx.ndim r) (fun a ->
                         if a = axis then Nx.R (0, 1) else Nx.A))
                    r
                in
                env.give c (held (V (Nx.cast (Nx.dtype c) first))))
            carry)
        (cts 0)
  | Moments (k, dt) ->
      if Option.is_some (cts 1) then nonlinear env "a running variance";
      Option.iter
        (fun (V w) ->
          let n = Nx.dim axis w and r = Nx.ndim w in
          let along = Array.init r (fun a -> if a = axis then n else 1) in
          let here = Nx.beside w in
          (* Each cotangent divided by its count and summed from each index on
             in the carrier of its dtype, which counts more terms than a narrow
             float holds, and rounded once. *)
          let cd = Nx.dtype w in
          let (D.Any c) = Nx_kernel.carrier (D.Any cd) in
          let count = Nx.arange_at here Nx.int32 1 (n + 1) 1 in
          let count = Nx.reshape along (Nx.cast c count) in
          let mean = Nx.div (Nx.cast c w) count in
          let r = Nx.cast cd (from_each ~by:env.name ~axis mean) in
          sweep env layout prog loads [| (k, D.Any dt, V r) |])
        (cts 0)
  | Monoid ((Prod | Max | Min), _, _) | Logsumexp _ | Arg _ ->
      if Option.is_some (cts 0) then
        nonlinear env "a running product or extreme"

(* Indexing *)

(* The positions of [x]'s elements in C order, in its shape, whole on each of
   its devices. *)
let iota x =
  let here = Nx.beside x in
  Nx.reshape (Nx.shape x)
    (Nx.arange_at here Nx.int64 0 (Array.fold_left ( * ) 1 (Nx.shape x)) 1)

let gather ~by ~axis idx x = Prim.eval ~by (Gather { axis; idx; x })

let scatter ~by combine ~unique ~axis idx updates into =
  Prim.eval ~by (Scatter { combine; unique; axis; idx; updates; into })

let gather_rule env ~axis idx x (V w) =
  match reference [ V (env.const idx); V w ] with
  | V r ->
      let idx = rebrand r (env.const idx) in
      let ct = rebrand r (with_dtype (Nx.dtype x) w) in
      let into = rebrand r (ct_zeros x) in
      let y = scatter ~by:env.name Add ~unique:false ~axis idx ct into in
      env.give x (fresh (V y))

(* A range gather's transpose: a scatter's [Add] of the cotangent at the
   positions the gather reads, each broadcast over the cells, one outside
   [x]'s axis dropped. *)
let ranges_rule env ~size starts ends x (V w) =
  let starts = env.const starts and ends = env.const ends in
  let a = Nx.ndim starts - 1 in
  let eval = { Ranges.eval = (fun op -> Prim.eval ~by:env.name op) } in
  let pos = Ranges.positions eval ~size starts ends in
  let cells = Nx.ndim x - a - 1 in
  let shape = Array.copy (Nx.shape x) in
  shape.(a) <- size;
  let pos =
    Nx.broadcast_to shape
      (Nx.reshape (Array.append (Nx.shape pos) (Array.make cells 1)) pos)
  in
  gather_rule env ~axis:a pos x (V w)

let scatter_rule env (combine : Nx_kernel.combine) ~unique ~axis idx updates
    into (V w) =
  match reference [ V (env.const idx); V w ] with
  | V r -> (
      let by = env.name in
      let idx = rebrand r (env.const idx) in
      let ct = rebrand r (with_dtype (Nx.dtype into) w) in
      let zeros x = rebrand r (ct_zeros x) in
      match combine with
      | Add ->
          if env.lin updates then
            env.give updates (fresh (V (gather ~by ~axis idx ct)));
          if env.lin into then env.give into (held (V ct))
      | Set ->
          if env.lin into then begin
            let y = scatter ~by Set ~unique ~axis idx (zeros updates) ct in
            env.give into (fresh (V y))
          end;
          if env.lin updates then begin
            let g = gather ~by ~axis idx ct in
            if unique then env.give updates (fresh (V g))
            else
              (* Of the updates to one target, the last in C order wins. *)
              let iota = rebrand r (iota updates) in
              let at = Nx.placement into and s = Nx.shape into in
              let none = rebrand r (Nx.full_at at Nx.int64 s (-1L)) in
              let won = scatter ~by Set ~unique:false ~axis idx iota none in
              let wins = Nx.equal (gather ~by ~axis idx won) iota in
              env.give updates (fresh (V (Nx.where wins g (Nx.zeros_like g))))
          end
      | Max | Min ->
          if env.lin updates || env.lin into then
            nonlinear env "a scatter by extreme")

(* Regions *)

(* Whether two regions share an element ({!Region.meet}). *)
let overlap a b = Region.meet (Region.axes a) (Region.axes b)

(* Whether two regions are one, element for element in order. *)
let same a b =
  Iarray.for_all2
    (fun (x : Move.range) (y : Move.range) ->
      x.start = y.start && x.count = y.count
      && (x.count <= 1 || x.step = y.step))
    a b

let whole_region s =
  Iarray.map (fun d -> ({ start = 0; count = d; step = 1 } : Move.range)) s

(* Movements *)

(* A window's cotangent [w] as pieces of [x], where its windows read each
   element once. Along a windowed axis, each tap's elements are a region by
   the windows' step; where a window ends one dilation before the next
   starts, or there is one window, all taps are one region by the dilation.
   [None] where two taps' regions may meet. *)
let window_pieces x (windows : Move.window iarray) w =
  let s = Nx.shape x and r = Nx.ndim x in
  let ws = Iarray.to_list windows in
  let range start count step : Move.range = { start; count; step } in
  (* An axis's taps: [None] for all of them as one region, else one. *)
  let taps (v : Move.window) =
    let n = Nx.dim v.axis w in
    if n <= 1 || v.step = v.size * v.dilation then
      Some [ (None, range 0 (n * v.size) v.dilation) ]
    else if Region.once v n then
      Some
        (List.init v.size (fun j -> (Some j, range (j * v.dilation) n v.step)))
    else None
  in
  let taps = List.map taps ws in
  if Nx.numel w = 0 then Some []
  else if List.mem None taps then None
  else
    let taps = List.map Option.get taps in
    (* Each window's tap axis beside its axis, so that an axis and its taps
       read in C order are the region's elements in order. *)
    let at a = List.find_index (fun (v : Move.window) -> v.axis = a) ws in
    let beside a = match at a with Some i -> [ a; r + i ] | None -> [ a ] in
    let order = List.concat_map beside (List.init r Fun.id) in
    let w = Nx.transpose ~axes:order w in
    let piece choice =
      let region = Array.map (fun d -> range 0 d 1) s in
      let index = ref [] in
      for a = r - 1 downto 0 do
        match at a with
        | None -> index := Nx.A :: !index
        | Some i ->
            let tap, rg = List.nth choice i in
            region.(a) <- rg;
            let t = match tap with None -> Nx.A | Some j -> Nx.R (j, j + 1) in
            index := Nx.A :: t :: !index
      done;
      let counts = Array.map (fun (g : Move.range) -> g.count) region in
      (Iarray.of_array region, V (Nx.reshape counts (Nx.slice !index w)))
    in
    let rec choices = function
      | [] -> [ [] ]
      | t :: rest ->
          let cs = choices rest in
          List.concat_map (fun c -> List.map (fun cs -> c :: cs) cs) t
    in
    Some (List.map piece (choices taps))

(* A movement's cotangent [w] as a contribution to its operand [x]. A slice's is
   one piece of [x], and a read of windows that share no element one piece per
   tap, so that each element it reads receives its cotangent alone and every
   other element nothing. Each piece lies at [x]'s cotangent's placement, as nx
   assembles it: the walk places [w] at its value's, which a slice or a window
   gives its operand's, reading whole each axis it cuts. Windows that share
   elements fold [w] into [x]'s shape, [+0.] at each element they do not
   read. *)
let move_rule env (mv : Move.t) x (V w) =
  let w = with_dtype (Nx.dtype x) w in
  let s = Nx.shape x in
  match mv with
  | Reshape _ -> env.give x (held (V (Nx.reshape s w)))
  | Permute p ->
      (* The inverse map: each axis [p] lists at its place, each it leaves
         out a new axis, each it adds left out. *)
      let inv = Array.make (Nx.ndim x) (-1) in
      for i = 0 to Iarray.length p - 1 do
        let a = Iarray.get p i in
        if a >= 0 then inv.(a) <- i
      done;
      let inv = Iarray.of_array inv in
      env.give x (held (V (Prim.eval ~by:env.name (Move (Permute inv, w)))))
  | Broadcast b -> (
      (* Summed over each axis that repeats the operand. *)
      give_summed env x b (function
        | [] -> (V w, false)
        | axes -> (V (summed ~by:env.name axes w), true)))
  | Slice ranges -> env.give_pieces x [ (ranges, V w) ]
  | Window windows -> (
      match window_pieces x windows w with
      | Some ps -> env.give_pieces x ps
      | None ->
          let zeros = Iarray.init (Nx.ndim x) (fun _ -> 0) in
          let pad : Nx_kernel.pad =
            { lo = zeros; hi = zeros; interior = zeros; windows }
          in
          let shape = Iarray.of_array s in
          let y = Prim.eval ~by:env.name (Fold { shape; pad; x = w }) in
          env.give x (fresh (V y)))

(* A movement [mv]'s result's pieces [ps] as pieces of its operand [x]: each at
   its source ({!Region.source}), flipped where it runs backwards, its axes in
   the order the source runs them, a broadcast's copies summed from [+0.], at
   [x]'s cotangent's placement. On a cut placement a piece moves by flips and a
   permutation of its axes alone, which nx moves a cut through, and its source
   holds each cut axis whole. A flipped axis is never cut: nx reverses or slices
   backwards no cut axis. [None] where a piece does not move so. A piece of no
   element is none of [x]'s. *)
let moved_pieces ~by mv x ps =
  let s = Nx.shape x and p = ct_placement x in
  let cut = Nx.Placement.cut_axes p in
  let counts (src : Region.source) =
    Array.map (fun (g : Move.range) -> g.count) (Iarray.to_array src.region)
  in
  let source (r, _) =
    match Region.source mv s r with
    | Some src when cut <> [] ->
        (* A permutation where the piece's axes in [order] have the region's
           counts of more than one element. *)
        let c = counts src in
        let runs = List.filter (fun c -> c > 1) (Array.to_list c) in
        let part a = (Iarray.get r a : Move.range).count in
        let permuted = src.summed = [] && List.map part src.order = runs in
        if permuted && List.for_all (fun k -> c.(k) = s.(k)) cut then Some src
        else None
    | src -> src
  in
  let move (src : Region.source) (_, V v) =
    let v = if src.flipped = [] then v else Nx.flip ~axes:src.flipped v in
    let order = src.order in
    let v, copies =
      if order = List.sort compare order then (v, src.summed)
      else
        let axes = List.init (Nx.ndim v) Fun.id in
        let others = List.filter (fun a -> not (List.mem a order)) axes in
        let at a = Option.get (List.find_index (( = ) a) others) in
        (Nx.transpose ~axes:(others @ order) v, List.map at src.summed)
    in
    let v = if copies = [] then v else summed ~by copies v in
    let v = reshaped (counts src) v in
    if Nx.Placement.equal (Nx.placement v) p then Some (src.region, V v)
    else None
  in
  let some (r, _) = Iarray.for_all (fun (g : Move.range) -> g.count > 0) r in
  let ps = List.filter some ps in
  let srcs = List.map source ps in
  if List.exists Option.is_none srcs then None
  else
    let qs = List.map2 (fun src p -> move (Option.get src) p) srcs ps in
    if List.exists Option.is_none qs then None
    else Some (List.map Option.get qs)

(* Assemblies *)

let assemble_rule (type v s) env (dtype : (v, s) D.t) shape pieces (V w) =
  let w = with_dtype dtype w in
  let whole =
    Iarray.map
      (fun d -> ({ start = 0; count = d; step = 1 } : Move.range))
      shape
  in
  (* Each piece's region of the cotangent, from the last piece back, each region
     zeroed for the pieces before that it overlaps. *)
  let rec go running = function
    | [] -> ()
    | (region, x) :: earlier ->
        if env.lin x then
          env.give x
            (held (V (Prim.eval ~by:env.name (Move (Slice region, running)))));
        let running =
          if List.exists (fun (r, _) -> overlap r region) earlier then
            let counts = Iarray.map (fun (r : Move.range) -> r.count) region in
            let here = Nx.beside running in
            let zeros = Nx.zeros_at here dtype (Iarray.to_array counts) in
            Prim.eval ~by:env.name
              (Assemble
                 {
                   dtype;
                   shape;
                   fill = D.zero dtype;
                   pieces = [ (whole, running); (region, zeros) ];
                 })
          else running
        in
        go running earlier
  in
  go w (List.rev pieces)

(* Contractions

   [y[B, I, J] = Σ_K a[B, I, K] b[B, K, J]] is linear in each operand: the
   cotangent of one is the contraction of the other with [y]'s, its axes moved
   back to the operand's. A segmented contraction's transposes are segmented by
   the same ids: [a]'s of [Rows] by rows, [b]'s by contracting each group's
   rows, and each of [Contracting]'s by rows of the groups' axis. *)

(* [y] whose axis [r] is the operand's axis [order.(r)], in the operand's
   order. *)
let reorder order y =
  let perm = Array.make (Array.length order) 0 in
  Array.iteri (fun r q -> perm.(q) <- r) order;
  Nx.transpose ~axes:(Array.to_list perm) y

(* A block scale's factors, each repeated over its block of [shape], in [dt]. *)
let expanded (type v s e) (dt : (v, s) D.t) shape (scale : e Prim.scale) :
    (v, s, e) Nx.t =
  let blocks : (float, D.float64_elt, e) Nx.t =
    match scale with
    | Value s -> Nx.cast Nx.float64 s
    | Exponent e ->
        (* Code [e] scales by [2^(e - 127)], and [255] is NaN. *)
        let e = Nx.cast Nx.float64 e in
        Nx.where
          (Nx.equal e (Nx.scalar_like e 255.))
          (Nx.full_like e Float.nan)
          (Nx.exp2 (Nx.sub e (Nx.scalar_like e 127.)))
  in
  let es = Nx.shape blocks in
  let r = Array.length shape in
  let per a = if es.(a) = 0 then 0 else shape.(a) / es.(a) in
  let split = Array.concat (List.init r (fun a -> [| es.(a); 1 |])) in
  let wide = Array.concat (List.init r (fun a -> [| es.(a); per a |])) in
  Nx.cast dt (Nx.reshape shape (Nx.broadcast_to wide (Nx.reshape split blocks)))

let position x l =
  let rec go i = function
    | [] -> invalid_arg "Rune: an axis outside a contraction"
    | y :: l -> if x = y then i else go (i + 1) l
  in
  go 0 l

let scale_values env : 'd Prim.scale option -> value list = function
  | Some (Value s) -> [ V (env.const s) ]
  | Some (Exponent e) -> [ V (env.const e) ]
  | None -> []

let scale_at env r : 'd Prim.scale option -> 'e Prim.scale option = function
  | Some (Value s) -> Some (Value (rebrand r (env.const s)))
  | Some (Exponent e) -> Some (Exponent (rebrand r (env.const e)))
  | None -> None

(* Whether [x] is the [side] axis of a pair of [l]. *)
let rec paired side x = function
  | [] -> false
  | p :: l -> side p = x || paired side x l

(* The axes below [rank] that [keep] holds, in order. *)
let axes_where keep rank =
  let rec go x acc =
    if x < 0 then acc else go (x - 1) (if keep x then x :: acc else acc)
  in
  go (rank - 1) []

let contract_rule env ~batch ~con ~acc ~a ~b ~a_scale ~b_scale ~segments w =
  let batch = Iarray.to_list batch and con = Iarray.to_list con in
  let nb = List.length batch in
  (* [b]'s axis of rows, which is no free axis; [-1] for none. *)
  let rows_b =
    match segments with Some (Nx_kernel.Rows r) -> r.b_axis | _ -> -1
  in
  let free side rank skip =
    axes_where
      (fun x -> (not (paired side x batch || paired side x con)) && x <> skip)
      rank
  in
  let ra = Nx.ndim a and rb = Nx.ndim b in
  let a_free = free fst ra (-1) and b_free = free snd rb rows_b in
  let a_con = axes_where (fun x -> paired fst x con) ra in
  let b_con = axes_where (fun x -> paired snd x con) rb in
  let to_b x = snd (List.find (fun (y, _) -> y = x) con) in
  let to_a x = fst (List.find (fun (_, y) -> y = x) con) in
  let lead =
    match segments with Some (Nx_kernel.Contracting _) -> 1 | _ -> 0
  in
  (* The cotangent's axes: the groups', the batch, then [a]'s and [b]'s free
     ones. *)
  let na = List.length a_free in
  let ct_batch i = lead + i and ct_a m = lead + nb + m in
  let ct_b m = lead + nb + na + m in
  let batch_a = List.map fst batch and batch_b = List.map snd batch in
  let ids =
    match segments with
    | Some (Nx_kernel.Rows r) -> [ V (env.const r.ids) ]
    | Some (Contracting r) -> [ V (env.const r.ids) ]
    | None -> []
  in
  if env.lin a && env.lin b then
    nonlinear env "a contraction with another tangent";
  let other = if env.lin a then V (env.const b) else V (env.const a) in
  match
    reference
      ((w :: other :: ids) @ scale_values env a_scale
     @ scale_values env b_scale)
  with
  | V r ->
      let by = env.name in
      let ids o = rebrand r (env.const o) in
      let contract ~batch ~contracting ~segments x x_scale y y_scale out =
        Prim.eval ~by
          (Contract
             {
               batch = Iarray.of_list batch;
               contracting = Iarray.of_list contracting;
               acc;
               out;
               a = x;
               b = y;
               init = None;
               a_scale = x_scale;
               b_scale = y_scale;
               segments;
               sum = false;
             })
      in
      let rec in_order r = function
        | [] -> true
        | q :: order -> q = r && in_order (r + 1) order
      in
      (* A contraction's result is its own memory in C order, its axes reordered
         a view of it. *)
      let give x scale order y =
        let fresh = ref (in_order 0 order) in
        let y = if !fresh then y else reorder (Array.of_list order) y in
        let y =
          match scale_at env r scale with
          | None -> y
          | Some s ->
              fresh := true;
              Nx.mul y (expanded (Nx.dtype x) (Nx.shape x) s)
        in
        env.give x { v = V y; fresh = !fresh }
      in
      let flip l = List.map (fun (p, q) -> (q, p)) l in
      (* [x]'s cotangent from the unsegmented product of [p], scaled by [ps],
         by [q], scaled by [qs], whose result's axes are [x]'s in [order], the
         product of [q] by [p] coming in [swapped]. Where only [swapped] is
         [x]'s own order, a real product of unscaled operands is taken that
         way: its own memory, where a reordered one is a view, which the
         gradient copies. The swap exchanges the product's rows and columns
         and keeps the numbering of its contracted indices, which leave the
         host's association as it was (nx_cpu.mli, Order); a complex product
         would add its imaginary part's terms the other way round. *)
      let product x scale ~batch ~contracting p ps q qs order swapped =
        if
          Option.is_none ps && Option.is_none qs
          && (not (D.is D.Complex (Nx.dtype x)))
          && (not (in_order 0 order))
          && in_order 0 swapped
        then
          give x scale swapped
            (contract ~batch:(flip batch) ~contracting:(flip contracting)
               ~segments:None q None p None (Nx.dtype x))
        else
          give x scale order
            (contract ~batch ~contracting ~segments:None p ps q qs
               (Nx.dtype x))
      in
      let (V w) = w in
      if env.lin a then begin
        let b' = rebrand r (env.const b) in
        let ct = rebrand r w in
        let pairs = List.mapi (fun i bi -> (ct_batch i, bi)) batch_b in
        let meets = List.mapi (fun m bx -> (ct_b m, bx)) b_free in
        let bs = scale_at env r b_scale in
        match segments with
        | None ->
            product a a_scale ~batch:pairs ~contracting:meets ct None b' bs
              (batch_a @ a_free @ List.map to_a b_con)
              (batch_a @ List.map to_a b_con @ a_free)
        | Some (Rows s) ->
            let segments =
              Some
                (Nx_kernel.Rows
                   {
                     ids = ids s.ids;
                     a_axis = ct_a (position s.a_axis a_free);
                     b_axis = s.b_axis;
                   })
            in
            let y =
              contract ~batch:pairs ~contracting:meets ~segments ct None b' bs
                (Nx.dtype a)
            in
            give a a_scale (batch_a @ a_free @ List.map to_a b_con) y
        | Some (Contracting s) ->
            (* Each index of the pair reads its group's slice of [y]. *)
            let segments =
              Some
                (Nx_kernel.Rows
                   {
                     ids = ids s.ids;
                     a_axis = snd (List.nth con s.pair);
                     b_axis = 0;
                   })
            in
            let y =
              contract ~batch:(flip pairs) ~contracting:(flip meets) ~segments
                b' bs ct None (Nx.dtype a)
            in
            give a a_scale (batch_a @ List.map to_a b_con @ a_free) y
      end
      else if env.lin b then begin
        let a' = rebrand r (env.const a) in
        let ct = rebrand r w in
        let pairs = List.mapi (fun i ai -> (ai, ct_batch i)) batch_a in
        let meets = List.mapi (fun m ax -> (ax, ct_a m)) a_free in
        let segments, groups =
          match segments with
          | None -> (None, [])
          | Some (Rows s) ->
              (* Each group's rows sum into its slice of [b]. *)
              ( Some
                  (Nx_kernel.Contracting
                     {
                       ids = ids s.ids;
                       groups = Nx.dim s.b_axis b;
                       pair = position s.a_axis a_free;
                     }),
                [ s.b_axis ] )
          | Some (Contracting s) ->
              ( Some
                  (Nx_kernel.Rows
                     {
                       ids = ids s.ids;
                       a_axis = fst (List.nth con s.pair);
                       b_axis = 0;
                     }),
                [] )
        in
        let as_ = scale_at env r a_scale in
        match segments with
        | None ->
            product b b_scale ~batch:pairs ~contracting:meets a' as_ ct None
              (batch_b @ List.map to_b a_con @ b_free)
              (batch_b @ b_free @ List.map to_b a_con)
        | Some _ ->
            let y =
              contract ~batch:pairs ~contracting:meets ~segments a' as_ ct None
                (Nx.dtype b)
            in
            give b b_scale (groups @ batch_b @ List.map to_b a_con @ b_free) y
      end

(* Fourier transforms

   With [<u, v> = Re Σ u v], a complex transform's transpose is the same
   transform, its matrix symmetric. Each bin of a real transform but bin 0 and,
   for an even [n], bin [n/2] stands for two points, a conjugate pair. *)

(* [c] at each of [n/2 + 1] bins along [x]'s [axis], in [x]'s dtype: [1] at bin
   0 and, for an even [n], bin [n/2], [c] at the others. *)
let bins (type v s d) ~axis (x : (v, s, d) Nx.t) n c : (v, s, d) Nx.t =
  let k = (n / 2) + 1 and r = Nx.ndim x in
  let here = Nx.beside x in
  let j = Nx.arange_at here Nx.int32 0 k 1 in
  let at b = Nx.equal_s j (Int32.of_int b) in
  let ends = if n mod 2 = 0 then Nx.logical_or (at 0) (at (n / 2)) else at 0 in
  let w =
    Nx.where ends
      (Nx.ones_at here Nx.float64 [| k |])
      (Nx.full_at here Nx.float64 [| k |] c)
  in
  let shape = Array.init r (fun a -> if a = axis then k else 1) in
  Nx.reshape shape (Nx.cast (Nx.dtype x) w)

let last axes = Iarray.get axes (Iarray.length axes - 1)

let fft_rule (type d r) env (f : (d, r) Prim.fft) (V w) =
  let by = env.name in
  match f with
  | C2c { direction; axes; x } ->
      if env.lin x then
        let ct = with_dtype (Nx.dtype x) w in
        env.give x
          (fresh (V (Prim.eval ~by (Fft (C2c { direction; axes; x = ct })))))
  | R2c { dtype; axes; x } ->
      if env.lin x then
        (* [x̄_j = Re Σ_k w_k e^(-2πi jk/n)] over the bins: the real inverse
           transform of [conj w], bin [k] weighted by [1 / c_k]. *)
        let n = Nx.dim (last axes) x in
        let v = Nx.conjugate (with_dtype dtype w) in
        let v = Nx.mul v (bins ~axis:(last axes) v n 0.5) in
        let dtype = Nx.dtype x in
        env.give x
          (fresh (V (Prim.eval ~by (Fft (C2r { dtype; n; axes; x = v })))))
  | C2r { dtype; n; axes; x } ->
      if env.lin x then
        (* [x̄_k = c_k Σ_j w_j e^(+2πi jk/n)]: the conjugate of the forward real
           transform of [w], bin [k] weighted by [c_k]. *)
        let y =
          Prim.eval ~by
            (Fft (R2c { dtype = Nx.dtype x; axes; x = with_dtype dtype w }))
        in
        let y = Nx.conjugate y in
        env.give x (fresh (V (Nx.mul y (bins ~axis:(last axes) y n 2.))))

(* The rules *)

let rule (type r) env (op : r Prim.t) (cts : int -> value option) =
  let by = env.name in
  let first f = Option.iter f (cts 0) in
  match op with
  | Map { layout; prog; outs; loads; _ } ->
      let dts = Array.of_list (out_dtypes outs) in
      let rec given k acc =
        if k < 0 then acc
        else
          match cts k with
          | Some c -> given (k - 1) ((k, dts.(k), c) :: acc)
          | None -> given (k - 1) acc
      in
      let given = given (Array.length dts - 1) [] in
      if given <> [] then sweep env layout prog loads (Array.of_list given)
  | Reduce { layout; axes; prog; reductions; loads; _ } ->
      let given = reduce_cts env layout axes reductions cts in
      if given <> [] then sweep env layout prog loads (Array.of_list given)
  | Scan { layout; axis; prog; reduction; loads; carry; _ } ->
      scan_rule env layout axis prog reduction loads carry cts
  | Gather { axis; idx; x } ->
      first (fun w -> if env.lin x then gather_rule env ~axis idx x w)
  | Gather_ranges { size; starts; ends; x } ->
      first (fun w -> if env.lin x then ranges_rule env ~size starts ends x w)
  | Scatter { combine; unique; axis; idx; updates; into } ->
      first (scatter_rule env combine ~unique ~axis idx updates into)
  | Sort { x; _ } ->
      if env.lin x && (Option.is_some (cts 0) || Option.is_some (cts 1)) then
        nonlinear env "a sort"
  | Unique { keys; _ } -> if env.lin keys then nonlinear env "a numbering"
  | Fold { pad; x; shape = _ } ->
      first (fun (V w) ->
          if env.lin x then
            let dt = Nx.dtype x in
            let ct = with_dtype dt w in
            let layout = L.contiguous (Iarray.of_array (Nx.shape x)) in
            let y, () =
              Prim.eval ~by
                (Map
                   {
                     layout;
                     prog = P.identity dt;
                     outs = [ dt ];
                     loads = [| Padded { x = ct; fill = D.zero dt; pad } |];
                     at = None;
                   })
            in
            env.give x (fresh (V y)))
  | Assemble { dtype; shape; pieces; fill = _ } ->
      first (assemble_rule env dtype shape pieces)
  | Contract
      {
        batch;
        contracting;
        acc;
        a;
        b;
        init;
        a_scale;
        b_scale;
        segments;
        out = _;
        sum = _;
      } ->
      first (fun w ->
          Option.iter (fun i -> if env.lin i then env.give i (held w)) init;
          if env.lin a || env.lin b then
            contract_rule env ~batch ~con:contracting ~acc ~a ~b ~a_scale
              ~b_scale ~segments w)
  | Fft f -> first (fft_rule env f)
  | Linalg (Solve_triangular { triangle; adjoint; unit_diagonal; a; b }) ->
      first (fun (V w) ->
          if env.lin a then nonlinear env "a triangular solve's matrix";
          if env.lin b then
            match reference [ V (env.const a); V w ] with
            | V r ->
                (* [x = op(a)⁻¹ b] transposes to [op(a)⁻ᵀ w], unconjugated: the
                   solve by [op(a)]'s other transpose, through conjugates for a
                   complex [a]. *)
                let a = rebrand r (env.const a) in
                let ct = rebrand r (with_dtype (Nx.dtype b) w) in
                let solve b =
                  Prim.eval ~by
                    (Linalg
                       (Solve_triangular
                          {
                            triangle;
                            adjoint = not adjoint;
                            unit_diagonal;
                            a;
                            b;
                          }))
                in
                let y =
                  if D.is D.Complex (Nx.dtype b) then
                    Nx.conjugate (solve (Nx.conjugate ct))
                  else solve ct
                in
                env.give b (fresh (V y)))
  | Linalg _ ->
      let (Prim.Operands xs) = Prim.operands op in
      if List.exists (fun (Prim.Any x) -> env.lin x) xs then
        nonlinear env "a factorisation"
  (* Rune's other interpretations compose attention ({!Attention}): a
     linear program never holds it. *)
  | Attention _ ->
      let (Prim.Operands xs) = Prim.operands op in
      if List.exists (fun (Prim.Any x) -> env.lin x) xs then
        nonlinear env "attention"
  | Copy x -> first (fun w -> if env.lin x then env.give x (held w))
  | Move (mv, x) -> first (fun w -> if env.lin x then move_rule env mv x w)
  | Bitcast (dt, x) ->
      first (fun (V w) ->
          if env.lin x then begin
            if not (Scalar.same_coordinates (D.Any dt) (D.Any (Nx.dtype x)))
            then
              nonlinear env "a bitcast";
            (* A complex number's pairing with its parts' is [Re (u z) = u_re
               z_re - u_im z_im], so each bitcast's transpose conjugates. *)
            let w = with_dtype dt w in
            let y =
              if D.is D.Complex (Nx.dtype x) then
                Nx.conjugate (Prim.eval ~by (Bitcast (Nx.dtype x, w)))
              else Prim.eval ~by (Bitcast (Nx.dtype x, Nx.conjugate w))
            in
            env.give x (fresh (V y))
          end)
  | Place (_, x) ->
      (* The cotangent goes back as it lies, and the walk places it at [x]'s
         placement: after the sum over a broadcast's repeated axes where [x] is
         a broadcast. *)
      first (fun w -> if env.lin x then env.give x (held w))
  | Check _ -> ()

(* [lanes a]'s transpose, as JAX's all_gather's: the calling lane's row of the
   sum over the lanes of their cotangents [w] of every lane's [x]. *)
let lanes_transpose a (x : ('v, 's, 'd) Nx.t) (V w) =
  let w = with_dtype (Nx.dtype x) w in
  let total =
    Nx.sum ~axes:[ 0 ] (like w (Program.perform (Lanes (a, w))).(0))
  in
  let placement = Nx.beside w in
  let index = (Program.perform (Lane_index (a, placement, Some w))).(0) in
  let own = cast Nx.int32 (Nx.Placement.devices placement) index in
  let row = Nx.reshape [| 1 |] (Nx.cast Nx.int64 own) in
  V (Nx.reshape (Nx.shape x) (Nx.take ~axis:0 row total))

(* A linear call's transpose: its transpose program over the results'
   cotangents, zeros for one with none, and its residuals, or a pullback on
   values over the cotangents alone, its outputs given to the arguments. Where
   the call has its function, the transpose is itself a linear call whose
   transpose is that function, so that transposing it again applies the
   function. The additions reach the scopes around the backward pass. *)
let linear_call env ~name ~apply ~transpose ~args ~captures ~residuals ~forms
    cts =
  let ct k (F f) =
    match cts k with
    | Some c -> V (cast f.dtype (Nx.Placement.devices f.placement) c)
    | None -> V (Nx.zeros_at f.placement f.dtype (shape_of f.layout))
  in
  let cts = Array.mapi ct forms in
  let const = Array.map (fun (V r) -> V (env.const r)) in
  let out =
    match (apply, transpose) with
    | Some f, Traced t ->
        Program.run
          (Linear
             {
               name;
               apply = Some t;
               transpose = Traced f;
               args = cts;
               captures = const residuals;
               residuals = const captures;
               forms = Array.map form args;
             })
    | None, Traced t ->
        Program.threaded t (fun totals ->
            Program.eval ~totals t (Array.append cts (const residuals)))
    | _, Host pb ->
        (* A view each, which [pb] may donate: it marks the cotangent's memory
           shared, so no donation writes or frees it. *)
        let view (V c) =
          let whole = Iarray.of_array (Nx.shape c) in
          V (Prim.eval ~by:name (Move (Reshape whole, c)))
        in
        pb (Array.map view cts)
  in
  Array.iteri (fun k (V a) -> if env.lin a then env.give a (held out.(k))) args

(* Transposition *)

let next_bases (p : Program.t) =
  let n = Array.length p.eqns in
  let base = function Op { base; _ } | Do { base; _ } -> base in
  Array.init n (fun e -> if e + 1 < n then base p.eqns.(e + 1) else p.slots)

(* Running cotangents

   A variable's running cotangent is a whole value, or pieces of it at its
   cotangent's placement, latest first, each laid over those before it:
   its value is their assembly over [+0.], whose last piece wins, so an
   element no piece holds has received no contribution. A slice's or a
   window's contribution is pieces, and so are a movement's result's pieces
   moved to its operand; a whole one is a piece that covers the variable.
   Each piece of a contribution, which are disjoint, joins the running ones
   by one of three rules, from the latest held piece that shares an element
   with it:
   - where that piece has its region, the piece is added to it, the held one
     first;
   - where there is none, the piece is kept beside them;
   - otherwise it is laid over them, holding the sum of their assembly over
     [-0.], which adds to no term, at its region and the piece, the assembly
     first. Each element then holds its latest held piece's sum with the new
     one, or the new one alone.
   So each piece adds at most one to those held: [n] reads of one array that
   all share an element, as an erosion's taps, hold [n] pieces. A sum laid for
   each held piece the new one meets would double them with each read.
   The pieces are assembled once more where the cotangent is read. *)

(* The assembly over [+0.], or over [-0.] where [identity], of pieces of [x],
   latest first: the latest that covers [x], in order or backwards along each
   axis, alone where it is the earliest left, moved to its place by its region's
   slice, since reversing an axis is its own inverse. A flip's cotangent is so a
   flip. That piece, or a view of it, is held; an assembly is fresh. *)
let assembly ~by ~identity (V x) pieces =
  let s = Nx.shape x in
  let whole = whole_region (Iarray.of_array s) in
  let covers r =
    Iarray.for_all2
      (fun (w : Move.range) (a : Move.range) ->
        a.count = w.count && (a.count <= 1 || Int.abs a.step = 1))
      whole r
  in
  let rec upto = function
    | [] -> []
    | ((r, _) as p) :: rest -> if covers r then [ p ] else p :: upto rest
  in
  match upto pieces with
  | [ (r, v) ] when same r whole -> held v
  | [ (r, V v) ] when covers r -> held (V (Prim.eval ~by (Move (Slice r, v))))
  | pieces -> (
      match reference (List.rev_map snd pieces) with
      | V r ->
          let dtype = Nx.dtype x in
          let piece (region, V p) = (region, with_dtype dtype (rebrand r p)) in
          let fill = if identity then neg_zero dtype else D.zero dtype in
          fresh
            (V
               (Prim.eval ~by
                  (Assemble
                     {
                       dtype;
                       shape = Iarray.of_array s;
                       fill;
                       pieces = List.rev_map piece pieces;
                     }))))

(* [p]'s parameters' cotangents, given its outputs' [cts]: [None] for a
   parameter bound to a constant ([consts.(k) = Some v]) or one that receives no
   contribution. *)
let rec walk ~name ~fn (p : Program.t) consts cts =
  let owner = p.owner in
  let bound = Array.make p.slots None in
  Array.iteri (fun k c -> bound.(p.params.(k)) <- c) consts;
  let acc = Array.make p.slots None in
  (* The linear broadcasts that repeat their operands, by the variables made. *)
  let made = Array.make p.slots None in
  let var x = match Prim.payload owner x with Some (Var n) -> n | _ -> -1 in
  let lin x =
    let n = var x in
    n >= 0 && Option.is_none bound.(n)
  in
  let const (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t =
    let n = var x in
    if n < 0 then x
    else
      match bound.(n) with
      | Some v -> like x v
      | None -> invalid_arg (name ^ ": a tangent is read as a constant")
  in
  (* The reads of each variable, by equations and as an output. *)
  let reads = Array.make p.slots 0 in
  let read : 'v 's 'd. ('v, 's, 'd) Nx.t -> unit =
   fun x ->
    let n = var x in
    if n >= 0 then reads.(n) <- reads.(n) + 1
  in
  (* An operation over constants alone computes forward and its results are
     constants: a construct's linear part reads a value its known part keeps
     through the movements that make it ({!Trace}). *)
  let constant op =
    let any = ref false and linear = ref false in
    Prim.iteri
      (fun _ x ->
        any := true;
        read x;
        if lin x then linear := true)
      op;
    !any && not !linear
  in
  Array.iter
    (function
      | Op { by; op; base } when constant op ->
          let op = Prim.map const op in
          let r = Prim.eval ~by op in
          let at = ref base in
          Prim.iter_results
            (fun y ->
              bound.(!at) <- Some (V y);
              incr at)
            op r
      | Op { op = Move (Broadcast b, x); base; _ }
        when lin x && repeated b (Nx.shape x) <> [] ->
          made.(base) <- Some (b, V x)
      | Op _ -> ()
      | Do { c; _ } -> List.iter (fun (V x) -> read x) (operands c))
    p.eqns;
  Array.iter (fun (V x) -> read x) p.outputs;
  (* Every cotangent lies at its primal's placement: a variable's is placed
     there before its equation transposes it. Two contributions cut apart, or on
     two sets, are placed there before they are added; a whole one is added
     where a cut one lies, which nx routes by views. A broadcast's is left where
     it lies: its transpose sums over the axes it repeats, by partials where
     those are cut, and its operand's placement then holds the sum. *)
  let primal = ref [||] in
  let give x c =
    let n = var x in
    (* A contribution that is a sum, as a product's over a cut axis, closes
       where it lies: no cotangent is a sum. *)
    let c =
      let (V w) = c.v in
      let p = Nx.placement w in
      if is_sum p then
        fresh (V (Prim.eval ~by:name (Place (Nx.Placement.closed p, w))))
      else c
    in
    let (V w) = c.v in
    if not (Nx.Placement.equal (ct_placement x) (Nx.placement w)) then
      primal := mark !primal ~slots:(Array.length acc) n x;
    match acc.(n) with
    | None -> acc.(n) <- Some (Whole c)
    | Some (Whole a) when apart a c ->
        let x = primal_at !primal n in
        let c = sum (at_primal ~name x a) (at_primal ~name x c) in
        acc.(n) <- Some (Whole c)
    | Some (Whole a) -> acc.(n) <- Some (Whole (sum a c))
    | Some (Pieces (_, ps)) ->
        let a = assembly ~by:name ~identity:true (V x) ps in
        let c = at_primal ~name (primal_at !primal n) c in
        acc.(n) <- Some (Whole (sum a c))
  in
  let add a p = (sum (held a) (held p)).v in
  let give_pieces x ps =
    let n = var x in
    let whole = whole_region (Iarray.of_array (Nx.shape x)) in
    match (ps, acc.(n)) with
    | [], _ -> ()
    | [ (r, v) ], _ when same r whole -> give x (held v)
    | _, None -> acc.(n) <- Some (Pieces (V x, List.rev ps))
    | _, Some running -> (
        let hs =
          match running with
          | Whole a -> [ (whole, (at_primal ~name (primal_at !primal n) a).v) ]
          | Pieces (_, hs) -> hs
        in
        (* The rules of running cotangents, from the latest held piece the new
           one shares an element with. *)
        let rec join (r, p) = function
          | [] -> [ (r, p) ]
          | (q, a) :: rest when same q r -> (q, add a p) :: rest
          | ((q, _) :: _) as hs when overlap q r ->
              let (V b) = (assembly ~by:name ~identity:true (V x) hs).v in
              (r, add (V (Prim.eval ~by:name (Move (Slice r, b)))) p) :: hs
          | h :: rest -> h :: join (r, p) rest
        in
        let hs = List.fold_left (fun hs p -> join p hs) hs ps in
        acc.(n) <- Some (Pieces (V x, hs)))
  in
  (* Whether [op], a movement, gives its operand its result's running pieces,
     each moved to its source ({!moved_pieces}), which it does where they are
     pairwise disjoint and each moves: their assembly would give each element of
     the result no piece holds a [+0.], which the operand did not receive.
     Sources meet only through a broadcast or windows that share elements, each
     piece then a contribution of its own. *)
  let rec apart = function
    | [] -> true
    | (r, _) :: rest ->
        List.for_all (fun (q, _) -> not (overlap q r)) rest && apart rest
  in
  let passes (type r) (op : r Prim.t) running =
    match (op, running) with
    | Move (mv, x), Some (Pieces (_, ps)) when lin x && apart ps -> (
        match moved_pieces ~by:name mv x ps with
        | None -> false
        | Some qs ->
            if apart qs then give_pieces x qs
            else List.iter (fun q -> give_pieces x [ q ]) qs;
            true)
    | _ -> false
  in
  (* Variable [n]'s cotangent, its pieces assembled. *)
  let ct n =
    match acc.(n) with
    | None -> None
    | Some (Whole c) -> Some c
    | Some (Pieces (x, ps)) ->
        let c = assembly ~by:name ~identity:false x ps in
        acc.(n) <- Some (Whole c);
        Some c
  in
  let broadcast x =
    let n = var x in
    if n < 0 || reads.(n) <> 1 then None else made.(n)
  in
  let env = { name; lin; const; give; give_pieces; broadcast; fn } in
  Array.iteri
    (fun k c ->
      match (c, p.outputs.(k)) with
      | Some c, V y -> if lin y then give y (held c)
      | None, _ -> ())
    cts;
  let acc_at base k = Option.map (fun c -> c.v) (ct (base + k)) in
  let next = next_bases p in
  let reached base n =
    let k = ref 0 in
    while !k < n && Option.is_none acc.(base + !k) do
      incr k
    done;
    !k < n
  in
  let cts_at base n k =
    if k < n then Option.map (fun c -> c.v) (ct (base + k)) else None
  in
  for e = Array.length p.eqns - 1 downto 0 do
    (match p.eqns.(e) with
    | Op { op = Move (Broadcast _, _); _ } -> ()
    | Op { base; _ } | Do { base; _ } ->
        if Array.length !primal > 0 then
          for n = base to next.(e) - 1 do
            settle ~name !primal acc n
          done);
    match p.eqns.(e) with
    | Op { op; base; _ } ->
        let n = next.(e) - base in
        if (not (passes op acc.(base))) && reached base n then
          rule env op (cts_at base n)
    | Do { c = Lanes (a, x); base } -> (
        match ct base with
        | Some c when lin x -> give x (fresh (lanes_transpose a x c.v))
        | _ -> ())
    | Do
        {
          c =
            Linear { name; apply; transpose; args; captures; residuals; forms };
          base;
        } ->
        if reached base (Array.length forms) then
          linear_call env ~name ~apply ~transpose ~args ~captures ~residuals
            ~forms (acc_at base)
    | Do
        {
          c =
            Scan
              {
                step;
                length;
                trips;
                reverse;
                stop = None;
                init;
                xs;
                captures;
                _;
              };
          base;
        } ->
        let n = next.(e) - base in
        if reached base n then
          scan_rule env step ~length ~trips ~reverse ~init ~xs ~captures
            (cts_at base n)
    | Do { c = Operator o; base } ->
        (* An operator's transpose is its transposed operator. *)
        let n = Array.length o.forms in
        if reached base n then begin
          let cts =
            Array.mapi
              (fun k f ->
                match acc_at base k with
                | Some c -> c
                | None -> Loops.filled ~zero:true f)
              o.forms
          in
          let data = Array.map (fun (V d) -> V (const d)) o.data in
          let r =
            Program.perform
              (Operator
                 { o with transposed = not o.transposed; args = cts; data })
          in
          Array.iteri (fun k (V a) -> if lin a then give a (fresh r.(k))) o.args
        end
    | Do { c = Solve sv; base } ->
        (* A linear solve's transpose solves the transposed system, whose
           operator is traced here so that its errors name the entry point. *)
        let n = Array.length sv.b in
        if reached base n then begin
          if not sv.transposed then ignore (sv.system.transpose ~name:env.name);
          let cts =
            Array.mapi
              (fun k (V b) ->
                match acc_at base k with
                | Some c -> c
                | None -> Loops.filled ~zero:true (form (V b)))
              sv.b
          in
          let const = Array.map (fun (V d) -> V (env.const d)) in
          let r =
            Program.perform
              (Solve
                 {
                   sv with
                   transposed = not sv.transposed;
                   b = cts;
                   data = const sv.data;
                   captures = const sv.captures;
                 })
          in
          Array.iteri (fun k (V b) -> if lin b then give b (fresh r.(k))) sv.b
        end
    | Do { c = Attention_linear a as c; base } ->
        (* Attention's derivative transposes to itself, flipped, its data
           constants. *)
        let forms = Program.forms c in
        let n = Array.length forms in
        if reached base n then begin
          let cts =
            Array.mapi
              (fun k f ->
                match acc_at base k with
                | Some c -> c
                | None -> Loops.filled ~zero:true f)
              forms
          in
          let r =
            Program.perform
              (Attention_linear
                 {
                   a with
                   transposed = not a.transposed;
                   data = Array.map (fun (V d) -> V (env.const d)) a.data;
                   args = cts;
                 })
          in
          Array.iteri (fun k (V x) -> if lin x then give x (fresh r.(k))) a.args
        end
    | Do { c = Remat { body; args; _ }; base } ->
        let n = next.(e) - base in
        if reached base n then remat_rule env body args (cts_at base n)
    | Do { c = Call { body; args; site; _ }; base } ->
        let n = next.(e) - base in
        if reached base n then call_rule env body args site (cts_at base n)
    | Do { c = Switch _ as c; base } ->
        let n = next.(e) - base in
        if reached base n then switch_rule env c (cts_at base n)
    | Do { base; _ } ->
        if reached base (next.(e) - base) then
          invalid_arg (name ^ ": a loop has no transpose yet")
  done;
  let ps = !primal in
  if Array.length ps > 0 then
    Array.iteri
      (fun k c -> if Option.is_none c then settle ~name ps acc p.params.(k))
      consts;
  Array.mapi
    (fun k c -> if Option.is_none c then ct p.params.(k) else None)
    consts

(* A linear scan's transpose is the scan of its step's transpose over the same
   rows in the other order, as JAX transposes a scan: its carry holds the
   cotangents of the carries that receive one, a fixpoint, and the running sums
   of the linear captures' cotangents; its rows are the constant rows and the
   outputs' cotangents. A carry or a sum starts from the identity that keeps
   every sign, so that a single contribution is itself. *)
and scan_rule env (step : Program.t) ~length ~trips ~reverse ~init ~xs ~captures
    cts =
  let nc = Array.length init and nx = Array.length xs in
  let ncap = Array.length captures in
  let ny = Array.length step.outputs - nc - Array.length step.adds in
  let lin (V x) = env.lin x and const (V x) = V (env.const x) in
  let ct_c = Array.init nc cts
  and ct_y = Array.init ny (fun j -> cts (nc + j)) in
  if length = 0 then
    Array.iteri
      (fun k (V x) ->
        match ct_c.(k) with
        | Some c when env.lin x -> env.give x (held c)
        | _ -> ())
      init
  else
    let lx = Array.map lin xs and lk = Array.map lin captures in
    let cxs = Array.map const (Loops.pick (Array.map not lx) xs) in
    let ckk = Array.map const (Loops.pick (Array.map not lk) captures) in
    let gy = Array.map Option.is_some ct_y in
    let ys = Array.map Option.get (Loops.pick gy ct_y) in
    let nlk = Array.length (Loops.pick lk lk) in
    let caps = Loops.pick lk captures in
    let start k =
      match ct_c.(k) with
      | Some c -> c
      | None -> Loops.filled ~zero:false (form init.(k))
    in
    let rec fix m a (cf : form array) (af : form array) =
      let gained = Array.make nc false and gained_a = Array.make nlk false in
      let got = Array.make nc false in
      let has_row = ref [||] in
      let forms =
        Array.concat
          [
            Loops.pick m cf;
            Loops.pick a af;
            Array.map Loops.row cxs;
            Array.map Loops.row ys;
            Array.map form ckk;
          ]
      in
      let count m = Array.length (Loops.pick m m) in
      let lengths =
        [
          count m; count a; Array.length cxs; Array.length ys; Array.length ckk;
        ]
      in
      let transposed vs =
        match Loops.split lengths vs with
        | [ cc; ca; rx; ry; kk ] ->
            let some = Array.map Option.some in
            let none n = Array.make n None in
            let consts =
              Array.concat
                [
                  none nc;
                  Loops.merge lx
                    (none (Array.length (Loops.pick lx lx)))
                    (some rx);
                  Loops.merge lk (none nlk) (some kk);
                ]
            in
            let out_cts =
              Array.concat
                [
                  Loops.merge m (some cc) (none (nc - Array.length cc));
                  Loops.merge gy (some ry) (none (ny - Array.length ry));
                  none (Array.length step.adds);
                ]
            in
            let r = walk ~name:env.name ~fn:env.fn step consts out_cts in
            let carry =
              Array.init nc (fun k ->
                  gained.(k) <- (not m.(k)) && Option.is_some r.(k);
                  got.(k) <- Option.is_some r.(k);
                  match r.(k) with
                  | Some c -> Some c.v
                  | None ->
                      if m.(k) then Some (Loops.filled ~zero:false cf.(k))
                      else None)
            in
            let carry = Array.map Option.get (Loops.pick m carry) in
            let rcaps = Loops.pick lk (Array.sub r (nc + nx) ncap) in
            let accs = ref (Array.to_list ca) in
            let caps' =
              Array.mapi
                (fun j rc ->
                  gained_a.(j) <- (not a.(j)) && Option.is_some rc;
                  if not a.(j) then None
                  else
                    let acc = List.hd !accs in
                    accs := List.tl !accs;
                    match rc with
                    | Some c -> Some (sum (fresh acc) c).v
                    | None -> Some acc)
                rcaps
            in
            let caps' = Array.map Option.get (Loops.pick a caps') in
            let rrows = Loops.pick lx (Array.sub r nc nx) in
            has_row := Array.map Option.is_some rrows;
            Array.concat
              [
                carry;
                caps';
                Array.map
                  (fun c -> (Option.get c).v)
                  (Loops.pick !has_row rrows);
              ]
        | _ -> invalid_arg "Rune: a scan's transpose"
      in
      let prog, own = Trace.trace Body ~name:env.name forms transposed in
      if Array.exists Fun.id gained || Array.exists Fun.id gained_a then
        fix (Array.map2 ( || ) m gained) (Array.map2 ( || ) a gained_a) cf af
      else (prog, own, m, got, a, !has_row, cf)
    in
    let m = Array.map Option.is_some ct_c and a = Array.make nlk false in
    let cf = Array.init nc (fun k -> form (start k)) in
    let af = Array.map form caps in
    let prog, own, m, got, a, has_row, cf = fix m a cf af in
    let init' =
      Array.mapi
        (fun k f ->
          match ct_c.(k) with Some c -> c | None -> Loops.filled ~zero:false f)
        cf
    in
    let r =
      Program.perform
        (Scan
           {
             step = prog;
             length;
             trips = Option.map const trips;
             reverse = not reverse;
             stop = None;
             init =
               Array.append (Loops.pick m init')
                 (Array.map (Loops.filled ~zero:false)
                    (Loops.pick a (Array.map form caps)));
             xs = Array.append cxs ys;
             captures = Array.append ckk own;
             seeds = [||];
           })
    in
    let next = ref (-1) in
    let take () =
      incr next;
      r.(!next)
    in
    (* A carry's init receives no cotangent where the step's transpose gives the
       carry none: only the last row's could, and it is a zero; but where the
       rows that run are counted, none may run. *)
    Array.iteri
      (fun k (V x) ->
        if m.(k) then
          let c = take () in
          if (got.(k) || Option.is_some trips) && env.lin x then
            env.give x (held c))
      init;
    Array.iteri (fun j (V x) -> if a.(j) then env.give x (held (take ()))) caps;
    let lxs = Loops.pick lx xs in
    Array.iteri
      (fun j (V x) -> if has_row.(j) then env.give x (held (take ())))
      lxs

(* A linear switch's transpose is the switch, on the same index, of its
   branches' transposes, as JAX transposes a cond: each branch's over the
   constants and the results' cotangents, to the linear captures'. *)
and switch_rule env (sw : construct) cts =
  match sw with
  | Switch { name; index; branches; captures; _ } ->
      let la = Array.map (fun (V x) -> env.lin x) captures in
      let consts =
        Array.map
          (fun (V x) -> V (env.const x))
          (Loops.pick (Array.map not la) captures)
      in
      let lins = Loops.pick la captures in
      let no = Array.length (Program.switched branches) in
      let ct_y = Array.init no cts in
      let gy = Array.map Option.is_some ct_y in
      let ys = Array.map Option.get (Loops.pick gy ct_y) in
      let nc = Array.length consts and ny = Array.length ys in
      let forms = Array.map form (Array.append consts ys) in
      let lforms = Array.map form lins in
      let transposed (b : Program.t) vs =
        let cs = Array.sub vs 0 nc and gs = Array.sub vs nc ny in
        let tape, tcaps =
          taped ~name:env.name ~fn:env.fn lforms (fun ts ->
              eval b (Loops.merge la ts cs))
        in
        let nl = Array.length lins in
        let tconsts =
          Array.append (Array.make nl None) (Array.map Option.some tcaps)
        in
        let gys =
          let n = ref (-1) in
          Array.map
            (fun g ->
              if g then begin
                incr n;
                Some gs.(!n)
              end
              else None)
            gy
        in
        let r =
          walk ~name:env.name ~fn:env.fn tape tconsts
            (Array.init (Array.length tape.outputs) (fun j ->
                 if j < no then gys.(j) else None))
        in
        Array.mapi
          (fun k f ->
            match r.(k) with Some c -> c.v | None -> Loops.filled ~zero:true f)
          lforms
      in
      let traced =
        Array.map
          (fun b -> Trace.trace Staged ~name:env.name forms (transposed b))
          branches
      in
      let progs, own = unite traced ~params:(Array.length forms) in
      let (V ix) = index in
      let r =
        Program.perform
          (Switch
             {
               name;
               index = V (env.const ix);
               branches = progs;
               captures = Array.concat [ consts; ys; own ];
               seeds = [||];
             })
      in
      Array.iteri (fun k (V x) -> env.give x (fresh r.(k))) lins
  | _ -> invalid_arg "Rune: a switch's transpose"

(* A remat's transpose linearizes its function again at its constant arguments,
   then transposes that, so that the forward pass kept its arguments alone.
   Where a tracer stages it, it is the remat of that transpose over the constant
   arguments and the cotangents given, differentiated, as JAX transposes a
   checkpoint: compiled, it computes the function's values again apart from the
   forward pass's, once the cotangents are computed. Elsewhere it computes where
   it is, as that remat would. *)
and remat_rule env (body : Program.t) args cts =
  let name = env.name in
  let la = Array.map (fun (V x) -> env.lin x) args in
  let consts =
    Array.map
      (fun (V x) -> V (env.const x))
      (Loops.pick (Array.map not la) args)
  in
  let lins = Loops.pick la args in
  let n = Array.length lins in
  let given = Array.init (Array.length body.outputs) cts in
  let gc = Array.map Option.is_some given in
  (* The linear arguments' cotangents at the constant arguments [cs], given the
     cotangents [ws]. *)
  let transposed cs ws =
    let tape, captures =
      taped ~name ~fn:env.fn (Array.map form lins) (fun ts ->
          eval body (Loops.merge la ts cs))
    in
    let tconsts =
      Array.append (Array.make n None) (Array.map Option.some captures)
    in
    let out_cts =
      Loops.merge gc (Array.map Option.some ws)
        (Array.make (Array.length gc - Array.length ws) None)
    in
    Array.sub (walk ~name ~fn:env.fn tape tconsts out_cts) 0 n
  in
  let ws = Array.map Option.get (Loops.pick gc given) in
  if not (Program.staging ()) then
    let r = transposed consts ws in
    Array.iteri (fun k (V x) -> Option.iter (env.give x) r.(k)) lins
  else
    let nc = Array.length consts and got = ref [||] in
    let staged vs =
      let r =
        transposed (Array.sub vs 0 nc) (Array.sub vs nc (Array.length vs - nc))
      in
      got := Array.map Option.is_some r;
      Array.map (fun c -> (Option.get c).v) (Loops.pick !got r)
    in
    let ins = Array.append consts ws in
    let prog, own = Trace.trace Staged ~name (Array.map form ins) staged in
    let r =
      Program.perform
        (Remat
           {
             body = prog;
             args = Array.append ins own;
             seeds = [||];
             differentiated = true;
           })
    in
    let next = ref 0 in
    Array.iteri
      (fun k (V x) ->
        if !got.(k) then begin
          env.give x (held r.(!next));
          incr next
        end)
      lins

(* A linear call's transpose is the call of its program's transpose, as JAX
   transposes a compiled call's jaxpr: derived once per derivation at the call's
   site, over the constant arguments and the cotangents given, traced as a
   compiled function is, and compiled. *)
and call_rule env (body : Program.t) args site cts =
  let name = env.name in
  let la = Array.map (fun (V x) -> env.lin x) args in
  let nl = Array.map not la in
  let consts = Array.map (fun (V x) -> V (env.const x)) (Loops.pick nl args) in
  let na = Array.length body.adds in
  let no = Array.length body.outputs - na in
  let given = Array.init no cts in
  let gc = Array.map Option.is_some given in
  let ws = Array.map Option.get (Loops.pick gc given) in
  let ins = Array.append consts ws in
  let forms = Array.map form ins in
  let made () =
    let got = ref [||] in
    let transposed vs =
      let nc = Array.length consts in
      let cs = Array.sub vs 0 nc in
      let ws = Array.sub vs nc (Array.length vs - nc) in
      let none n = Array.make n None in
      let bound =
        Loops.merge la
          (none (Array.length args - nc))
          (Array.map Option.some cs)
      in
      let out_cts =
        Array.append
          (Loops.merge gc (Array.map Option.some ws)
             (none (no - Array.length ws)))
          (none na)
      in
      let r = walk ~name:env.name ~fn:env.fn body bound out_cts in
      let lin = Loops.pick la r in
      got := Array.map Option.is_some lin;
      Array.map (fun c -> (Option.get c).v) (Loops.pick !got lin)
    in
    let prog, _ = Trace.trace Jit ~name forms transposed in
    ((prog, forms), !got, None)
  in
  let derivation = Program.Transpose { linear = la; cts = gc } in
  let d = Program.derive site derivation forms made in
  let r =
    Program.run
      (Call { body = d.program; args = ins; site = d.at; seeds = [||] })
  in
  let next = ref 0 in
  Array.iteri
    (fun k (V x) ->
      if d.flags.(k) then begin
        env.give x (held r.(!next));
        incr next
      end)
    (Loops.pick la args)

let transpose l cts =
  let p = l.tape in
  let consts =
    Array.init (Array.length p.params) (fun k ->
        if k < l.ins then None else Some l.captures.(k - l.ins))
  in
  let out_cts = Array.make (Array.length p.outputs) None in
  Array.iteri
    (fun k c ->
      match (l.outs.(k), c) with
      | Some j, Some c -> out_cts.(j) <- Some c
      | _ -> ())
    cts;
  (* A backward pass offers nothing. *)
  Program.silenced (fun () ->
      Array.sub (walk ~name:l.name ~fn:l.fn l.tape consts out_cts) 0 l.ins)
