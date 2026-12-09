(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A two-operand pattern lowers to one kernel contraction between movements:

   a ──reshape──▶ a's names ─┐ ├─ Contract ─▶ batch, a's free, b's free b
   ──reshape──▶ b's names ─┘ │ permute, reshape ▼ the written result

   Each operand moves so that every name is one axis, its groups split and its
   unit axes dropped, by {!Pattern.between}, which carries an axis of one
   element by a map. The batch and summed names pair in [a]'s order. [init]
   takes the inverse movements into the kernel's order. *)

module D = Nx_array.Dtype
module M = Nx_array.Move

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

let pp_shape = Prim.pp_shape

(* Plans *)

(* Below a pattern, names are numbers: operands and results list them, and
   [ext.(n)] is name [n]'s extent. *)

type plan = {
  batch : (int * int) iarray;
  contracting : (int * int) iarray;
  order : int array; (* The kernel's axes in the result's names' order. *)
  names : int array; (* The result's names' extents, in written order. *)
  shape : int array; (* The result's shape. *)
  moves : M.t list * M.t list * M.t list * M.t list;
      (* The movements of [a] and [b] to their names, of [init] from the
         result's shape to its names, and of the result back: none where the
         shapes are the names already. *)
}

let still = ([], [], [], [])
let rec mem (n : int) = function [] -> false | x :: l -> x = n || mem n l

let index_of (n : int) l =
  let rec go i = function
    | [] -> raise Not_found
    | x :: rest -> if x = n then i else go (i + 1) rest
  in
  go 0 l

(* [f] of each of [ns]: an int array filled without a write barrier, which
   [Array.of_list] pays per element. *)
let ints f (ns : int list) =
  let a = Array.make (List.length ns) 0 in
  let rec fill i = function
    | [] -> a
    | n :: ns ->
        a.(i) <- f n;
        fill (i + 1) ns
  in
  fill 0 ns

(* The place of [n] in [ns], or [-1] where [ns] does not hold it. *)
let place (n : int) ns =
  let i = ref 0 in
  while !i < Array.length ns && ns.(!i) <> n do
    incr i
  done;
  if !i = Array.length ns then -1 else !i

(* The extents of the names [ns]. *)
let extents ext ns =
  let a = Array.make (Array.length ns) 0 in
  for i = 0 to Array.length ns - 1 do
    a.(i) <- ext.(ns.(i))
  done;
  a

(* The contraction of operands named [na] and [nb] into the names [nr], of the
   result [shape]. A name both operands hold is a batch name where the result
   keeps it, else summed; the batch and summed names pair in [a]'s order. The
   kernel's axes are the batch names, then [a]'s free names, then [b]'s. *)
let lower ~ext na nb nr shape =
  let la = Array.length na and lb = Array.length nb in
  let nbatch = ref 0 and nsummed = ref 0 in
  for i = 0 to la - 1 do
    if place na.(i) nb >= 0 then
      if place na.(i) nr >= 0 then incr nbatch else incr nsummed
  done;
  let nbatch = !nbatch and nsummed = !nsummed in
  let batch = Array.make nbatch (0, 0) in
  let summed = Array.make nsummed (0, 0) in
  (* [kernel.(k)] is the name of the kernel's axis [k]. *)
  let kernel = Array.make (la + lb - nbatch - (2 * nsummed)) 0 in
  let ib = ref 0 and is = ref 0 and ifa = ref nbatch in
  for i = 0 to la - 1 do
    let n = na.(i) in
    let j = place n nb in
    if j < 0 then begin
      kernel.(!ifa) <- n;
      incr ifa
    end
    else if place n nr >= 0 then begin
      batch.(!ib) <- (i, j);
      kernel.(!ib) <- n;
      incr ib
    end
    else begin
      summed.(!is) <- (i, j);
      incr is
    end
  done;
  let ifb = ref (la - nsummed) in
  for j = 0 to lb - 1 do
    if place nb.(j) na < 0 then begin
      kernel.(!ifb) <- nb.(j);
      incr ifb
    end
  done;
  let order = Array.make (Array.length nr) 0 in
  for i = 0 to Array.length nr - 1 do
    order.(i) <- place nr.(i) kernel
  done;
  {
    batch = Iarray.of_array batch;
    contracting = Iarray.of_array summed;
    order;
    names = extents ext nr;
    shape;
    moves = still;
  }

(* Patterns *)

(* Whether a layout holds names and [...] alone: each of its axes one name. *)
let plain l =
  List.for_all
    (function Pattern.Name _ | Ellipsis -> true | Group _ | Unit -> false)
    l

let plan ~by ~sizes (p : Pattern.t) a b =
  match p.operands with
  | [ _; _ ] when not p.plain ->
      invalid_argf
        "%s: %a takes a diagonal or sums within one operand; use Nx.einsum" by
        Pattern.pp p
  | [ _; _ ] ->
      let label k = if k = 0 then "a" else "b" in
      let ~extents:ext, ~operands, ~result, ~shape =
        Pattern.resolve ~by ~sizes ~label p [ a; b ]
      in
      let pl =
        lower ~ext (List.nth operands 0) (List.nth operands 1) result shape
      in
      (* Layouts of names alone ({!plain}) move nothing; any other moves by
         {!Pattern.between}. *)
      let src = p.operands in
      if List.for_all plain src && plain p.result then pl
      else
        let names = Array.length p.names in
        let covered = Array.length ext - names in
        let between = Pattern.between ~names ~covered ext in
        let named ns = List.map (fun n -> Pattern.Name n) (Array.to_list ns) in
        let nr = named result in
        let na = List.nth operands 0 and nb = List.nth operands 1 in
        {
          pl with
          moves =
            ( between (List.nth src 0) (named na) ~shape:(extents ext na) (snd a),
              between (List.nth src 1) (named nb) ~shape:(extents ext nb)
                (snd b),
              between p.result nr ~shape:pl.names shape,
              between nr p.result ~shape pl.names );
        }
  | [ _ ] ->
      invalid_argf "%s: %a has one operand; use Nx.rearrange" by Pattern.pp p
  | operands ->
      invalid_argf "%s: %a has %d operands; use Nx.einsum" by Pattern.pp p
        (List.length operands)

(* Result dtypes *)

(* Refuses an operand, named [label], that is not exact into [dt]. *)
let exact_into (type v s w r d) ~by label (dt : (v, s) D.t)
    (x : (w, r, d) Value.t) =
  let dx = Prim.dtype x in
  if not (D.exact dx dt) then
    invalid_argf
      "%s: %s %s is not exact into %s (Nx.Dtype.exact); write Nx.cast Nx.%s \
       %s, or cast the result of a contraction into a wider dtype"
      by (D.name dx) label (D.name dt) (D.name dt) label

(* The accumulator of a result of [dt]. *)
let carried dt = Nx_kernel.carrier (D.Any dt)

(* Evaluation *)

let permute ~by order x = Eval.move ~by (M.Permute (Iarray.of_array order)) x

let identity order =
  let rec go i = i = Array.length order || (order.(i) = i && go (i + 1)) in
  go 0

let inverse order =
  let inv = Array.make (Array.length order) 0 in
  Array.iteri (fun i j -> inv.(j) <- i) order;
  inv

let operand x = (D.name (Prim.dtype x), Prim.shape x)

(* [x] through the movements [ms]: a reshape that {!Eval.reshape} checks, and an
   axis map. *)
let rec moved ~by ms x =
  match ms with
  | [] -> x
  | (m : M.t) :: ms ->
      let x =
        match m with
        | Reshape s -> Eval.reshape ~by (Iarray.to_array s) x
        | Permute p -> Eval.mapped ~by p x
        | m -> Eval.move ~by m x
      in
      moved ~by ms x

(* The map that keeps an operand's axes [kept] of its [r], in order, the others
   of one element: none where it keeps them all. *)
let kept_axes r kept =
  if List.length kept = r then [] else [ M.Permute (Iarray.of_list kept) ]

let init_to ~by shape init =
  let fits =
    match Prim.merge (Prim.shape init) shape with
    | Ok s -> s = shape
    | Error _ -> false
  in
  if not fits then
    invalid_argf "%s: ~init is %a, which does not broadcast to the result's %a"
      by pp_shape (Prim.shape init) pp_shape shape;
  Eval.broadcast ~by shape init

(* [pl] applied to [a] and [b]: each reshaped to its names, contracted, and
   moved into the result's layout. *)
let run (type v s a b c e d) ~by ?sum ~acc ?init (dt : (v, s) D.t) pl
    (a : (a, b, d) Value.t) (b : (c, e, d) Value.t) : (v, s, d) Value.t =
  if D.is D.Boolean dt then invalid_argf "%s: the result's dtype is bool" by;
  let ma, mb, mi, mr = pl.moves in
  let init =
    Option.map
      (fun i ->
        let i = moved ~by mi (init_to ~by pl.shape i) in
        if identity pl.order then i else permute ~by (inverse pl.order) i)
      init
  in
  let batch = pl.batch and contracting = pl.contracting in
  let y =
    Eval.contract ~by ?sum ~batch ~contracting ~acc dt (moved ~by ma a)
      (moved ~by mb b) init
  in
  (* The kernel's result in the result's layout, over the kernel's memory. *)
  if identity pl.order && mr = [] then y
  else
    Eval.owned ~by
      (fun y ->
        let y = if identity pl.order then y else permute ~by pl.order y in
        moved ~by mr y)
      y

let contract ~by ?sum ?(sizes = []) ?init dt p a b =
  if D.is D.Boolean dt then invalid_argf "%s: the result's dtype is bool" by;
  exact_into ~by "a" dt a;
  exact_into ~by "b" dt b;
  let pl = plan ~by ~sizes p (operand a) (operand b) in
  run ~by ?sum ~acc:(carried dt) ?init dt pl a b

(* [a] and [b], of shapes [sa] and [sb], for a message. *)
let both a b sa sb =
  Format.asprintf "%s %a and %s %a"
    (D.name (Prim.dtype a))
    pp_shape sa
    (D.name (Prim.dtype b))
    pp_shape sb

(* The leading axes, aligned at their last, are batch axes where both operands
   hold the result's extent, and free axes of the operand that holds it where
   the other's extent is 1 or the other lacks the axis: an operand's unit axis
   drops, and no operand is broadcast. A 1-d [a] has no row and a 1-d [b] no
   column. The plan is read off the shapes: the kernel's axes are the batch
   axes, a's free axes and row, then b's free axes and column. *)
let matmul ~by ?sum a b =
  let sa = Prim.shape a and sb = Prim.shape b in
  let ra = Array.length sa and rb = Array.length sb in
  let both () = both a b sa sb in
  if ra = 0 || rb = 0 then invalid_argf "%s: an operand is 0-d; %s" by (both ());
  let k = sa.(ra - 1) and k' = if rb = 1 then sb.(0) else sb.(rb - 2) in
  if k <> k' then
    invalid_argf "%s: inner extents %d and %d differ; %s" by k k' (both ());
  let lead_a = if ra <= 2 then [||] else Array.sub sa 0 (ra - 2) in
  let lead_b = if rb <= 2 then [||] else Array.sub sb 0 (rb - 2) in
  let lead =
    match Prim.merge lead_a lead_b with
    | Ok s -> s
    | Error _ ->
        invalid_argf "%s: the leading axes do not broadcast; %s" by (both ())
  in
  let l = Array.length lead in
  let holds s i =
    let j = i - (l - Array.length s) in
    j >= 0 && s.(j) = lead.(i)
  in
  let in_a i = holds lead_a i in
  let in_b i = holds lead_b i || not (in_a i) in
  let count p =
    let c = ref 0 in
    for i = 0 to l - 1 do
      if p i then incr c
    done;
    !c
  in
  let la = count in_a and lb = count in_b in

  let nbatch = la + lb - l in
  let rows = if ra = 1 then 0 else 1 and cols = if rb = 1 then 0 else 1 in
  let r = l + rows + cols in
  let batch = if nbatch = 0 then [||] else Array.make nbatch (0, 0) in
  let shape = Array.make r 0 and order = Array.make r 0 in
  (* The next place of each kind: [next_a] and [next_b] among each operand's
     axes; [next_batch], [next_free_a] and [next_free_b] among the kernel's
     axes, for a batch axis, a free axis of a after the batch axes, and one of
     b after a's row. *)
  let next_a = ref 0 and next_b = ref 0 in
  let next_batch = ref 0 in
  let next_free_a = ref nbatch and next_free_b = ref (la + rows) in
  for i = 0 to l - 1 do
    let of_a = in_a i and of_b = in_b i in
    shape.(i) <- lead.(i);
    if of_a && of_b then begin
      batch.(!next_batch) <- (!next_a, !next_b);
      order.(i) <- !next_batch;
      incr next_batch
    end
    else if of_a then begin
      order.(i) <- !next_free_a;
      incr next_free_a
    end
    else begin
      order.(i) <- !next_free_b;
      incr next_free_b
    end;
    if of_a then incr next_a;
    if of_b then incr next_b
  done;
  if rows = 1 then begin
    shape.(l) <- sa.(ra - 2);
    order.(l) <- la
  end;
  if cols = 1 then begin
    shape.(r - 1) <- sb.(rb - 1);
    order.(r - 1) <- r - 1
  end;
  let pl =
    {
      batch = Iarray.of_array batch;
      contracting = [| (la + rows, lb) |];
      order;
      names = shape;
      shape;
      moves =
        (* An operand moves only where it drops a leading axis. *)
        (if la = Array.length lead_a && lb = Array.length lead_b then still
         else
           (* An operand's axes the kernel reads: its leading axes that hold the
              result's extent, then its last one or two. *)
           let held r lead_x inn =
             let off = l - Array.length lead_x in
             List.filter
               (fun j -> inn (j + off))
               (List.init (Array.length lead_x) Fun.id)
             @ List.init
                 (r - Array.length lead_x)
                 (fun i -> Array.length lead_x + i)
           in
           ( kept_axes ra (held ra lead_a in_a),
             kept_axes rb (held rb lead_b in_b),
             [],
             [] ));
    }
  in
  let dt = Prim.dtype a in
  run ~by ?sum ~acc:(carried dt) dt pl a b

(* [a]'s rows, [[| p; k |]], each by the matrix of [b], [[| e; k; n |]], its id
   in [ids], [[| p |]], names, from its row of [init], [[| p; n |]]: one [Rows]
   contraction, accumulated as {!matmul}'s. *)
let rows ~by ?(sum = false) ?init ids a b =
  let dt = Prim.dtype a in
  if D.is D.Boolean dt then invalid_argf "%s: the result's dtype is bool" by;
  let acc = carried dt in
  Eval.eval ~by
    (Value.Contract
       {
         batch = [||];
         contracting = [| (1, 1) |];
         acc;
         out = dt;
         a;
         b;
         init;
         a_scale = None;
         b_scale = None;
         segments = Some (Rows { ids; a_axis = 0; b_axis = 0 });
         sum;
       })

(* [a] and [b] contracted along the axis pairs [batch] and [contracting],
   the result's axes the kernel's own: the batch axes, then [a]'s others,
   then [b]'s, each in its operand's order. The plan moves no operand and no
   result. *)
let along ~by ?sum ~batch ~contracting a b =
  let sa = Prim.shape a and sb = Prim.shape b in
  let taken s pairs side =
    let t = Array.make (Array.length s) false in
    Iarray.iter (fun p -> t.(side p) <- true) pairs;
    t
  in
  let free s pairs side =
    let ta = taken s pairs side in
    let tb = taken s batch side in
    List.filteri (fun i _ -> not (ta.(i) || tb.(i))) (Array.to_list s)
  in
  let shape =
    Array.of_list
      (List.map (fun (i, _) -> sa.(i)) (Iarray.to_list batch)
      @ free sa contracting fst @ free sb contracting snd)
  in
  let pl =
    {
      batch;
      contracting;
      order = Array.init (Array.length shape) Fun.id;
      names = shape;
      shape;
      moves = still;
    }
  in
  let dt = Prim.dtype a in
  run ~by ?sum ~acc:(carried dt) dt pl a b

(* [a]'s last axis against [b]'s only axis or its second to last. *)
let dot ~by ?sum a b =
  let sa = Prim.shape a and sb = Prim.shape b in
  let ra = Array.length sa and rb = Array.length sb in
  if ra = 0 || rb = 0 then
    invalid_argf "%s: an operand is 0-d; %s" by (both a b sa sb);
  let kb = if rb = 1 then 0 else rb - 2 in
  if sa.(ra - 1) <> sb.(kb) then
    invalid_argf "%s: summed extents %d and %d differ; %s" by sa.(ra - 1)
      sb.(kb) (both a b sa sb);
  along ~by ?sum ~batch:[||] ~contracting:[| (ra - 1, kb) |] a b

(* Several operands *)

(* The most operands [einsum] plans: the tree for [n] takes 3^n steps, about
   12 ms at this bound on the bench row contract/einsum-plan-11, and each
   operand more triples it. *)
let max_operands = 11

(* Counts of multiply-adds, held at [max_int] past it. *)
let mul a b = if a <> 0 && b > max_int / a then max_int else a * b
let add a b = if a > max_int - b then max_int else a + b
let rec popcount s = if s = 0 then 0 else 1 + popcount (s land (s - 1))

(* The names of a pattern of several operands, numbered: the bit set of the
   operands holding each, whether the result keeps it, and its extent. *)
type table = { held : int array; kept : bool array; extent : int array }

(* The work of contracting the parts [t] and [u] of the set [s], from the
   [j]th name on, times [w]: the product of the extents of the names it
   meets. A name meets it where [s] holds it, unless every operand holding it
   lies in one part and the result drops it: that part summed it. *)
let rec work tb s t u j w =
  if j = Array.length tb.held then w
  else
    let h = tb.held.(j) in
    let summed = (not tb.kept.(j)) && (h land t = h || h land u = h) in
    let w = if h land s <> 0 && not summed then mul w tb.extent.(j) else w in
    work tb s t u (j + 1) w

(* The number of names the value of the set [s] holds, from the [j]th name
   on, plus [r]: those [s] holds that the result or an operand outside [s]
   needs. *)
let rec rank tb full s j r =
  if j = Array.length tb.held then r
  else
    let h = tb.held.(j) in
    let live = h land s <> 0 && (tb.kept.(j) || h land (full lxor s) <> 0) in
    rank tb full s (j + 1) (if live then r + 1 else r)

(* Whether the part [t] wins a tie with [t']: it holds more operands, or as
   many and the earliest operand one of them lacks. *)
let better t t' =
  let c = popcount t and c' = popcount t' in
  let d = t lxor t' in
  c > c' || (c = c' && t land d land -d <> 0)

(* The order in which to contract operands of names [ops] into the names
   [result], as each set of operands' left part: [split.(s)] for a bit set [s]
   of two operands or more, [0] where no tree of [s] keeps every value within
   the layout's ranks. It is the tree with the least work in all among those,
   and of splits of equal work the left part holds the set's earliest
   operand, then [better] decides. Each set's best split is found from its
   subsets' best: 3^n steps for n operands. *)
let order ~ext ~result ops =
  let n = Array.length ops in
  let full = (1 lsl n) - 1 in
  let names = List.sort_uniq Int.compare (List.concat (Array.to_list ops)) in
  let holders nm =
    let h = ref 0 in
    Array.iteri (fun i ns -> if mem nm ns then h := !h lor (1 lsl i)) ops;
    !h
  in
  let tb =
    {
      held = Array.of_list (List.map holders names);
      kept = Array.of_list (List.map (fun nm -> mem nm result) names);
      extent = Array.of_list (List.map (Array.get ext) names);
    }
  in
  let total = Array.make (full + 1) 0 and split = Array.make (full + 1) 0 in
  let built s = s land (s - 1) = 0 || split.(s) <> 0 in
  for s = 1 to full do
    let low = s land -s in
    let rest = s lxor low in
    let fits = s = full || rank tb full s 0 0 <= Nx_array.Layout.max_rank in
    (* Each part [t] holding [low], over the subsets of [rest] but itself. *)
    let sub = ref 0 in
    while fits && rest <> 0 && !sub <> rest do
      let t = low lor !sub in
      let u = s lxor t in
      if built t && built u then begin
        let w = add (add total.(t) total.(u)) (work tb s t u 0 1) in
        if
          split.(s) = 0 || w < total.(s) || (w = total.(s) && better t split.(s))
        then begin
          total.(s) <- w;
          split.(s) <- t
        end
      end;
      sub := (!sub - rest) land rest
    done
  done;
  split

(* Two parts' contraction into [into], of names [names] and shape [shape]:
   the names both hold and [names] lacks are summed, in [w]. *)
let pair (type x y d) ~by ?sum ~ext w (into : (x, y) D.t) names shape
    (na, l) (nb, r) : (x, y, d) Value.t =
  match (l, r) with
  | Value.Any a, Value.Any b ->
      let lowered =
        lower ~ext (Array.of_list na) (Array.of_list nb) (Array.of_list names)
          shape
      in
      run ~by ?sum ~acc:(D.Any w) into lowered a b

(* The einsum of the operands of names [ns], [leaf i] the [i]th, into the
   result's names [nr] and [shape], through the tree of fewest
   multiply-adds. *)
let tree (type v s d) ~by ?sum ~ext p w (dt : (v, s) D.t) ns nr shape
    (leaf : int -> int list * d Value.any) : (v, s, d) Value.t =
  let n = Array.length ns in
  let split = order ~ext ~result:nr ns in
  let full = (1 lsl n) - 1 in
  if split.(full) = 0 then
    invalid_argf "%s: %a: every order holds a value of more than %d axes" by
      Pattern.pp p Nx_array.Layout.max_rank;
  (* The names of the set [s]'s value, in the kernel's order so that no
     intermediate moves, and the value, in [w]. *)
  let rec value s =
    if s land (s - 1) = 0 then leaf (popcount (s - 1))
    else
      let t = split.(s) in
      let ((na, _) as l) = value t and ((nb, _) as r) = value (s lxor t) in
      let rec outside nm i =
        i < n
        && (((1 lsl i) land s = 0 && mem nm ns.(i)) || outside nm (i + 1))
      in
      let needed nm = mem nm nr || outside nm 0 in
      let names =
        List.filter (fun nm -> mem nm nb && needed nm) na
        @ List.filter (fun nm -> not (mem nm nb)) na
        @ List.filter (fun nm -> not (mem nm na)) nb
      in
      let shape = Array.of_list (List.map (Array.get ext) names) in
      (names, Value.Any (pair ~by ~ext w w names shape l r))
  in
  let t = split.(full) in
  pair ~by ?sum ~ext w dt nr shape (value t) (value (full lxor t))

(* Within one operand *)

let rec count (n : int) = function
  | [] -> 0
  | x :: l -> (if x = n then 1 else 0) + count n l

let uniq ns = List.fold_left (fun u n -> if mem n u then u else u @ [ n ]) [] ns

(* The names an operand of names [ns] holds once, then those it repeats. *)
let diagonal_names ns =
  List.filter (fun n -> count n ns = 1) ns
  @ List.filter (fun n -> count n ns > 1) (uniq ns)

(* [x], of names [ns], where each name it repeats takes one index on all of its
   axes: those [k] axes, of extent [e], moved last and merged, then every [1 + e
   + ⋯ + e^(k-1)]th element of the merged axis taken from the first. Its names
   are [diagonal_names ns]. *)
let diagonals ~by ~ext ~moves ns x =
  let x = moved ~by moves x in
  let names = diagonal_names ns in
  if List.length names = List.length ns then x
  else
    let axes = List.init (List.length ns) Fun.id in
    let places n = List.filter (fun i -> List.nth ns i = n) axes in
    let order = Array.of_list (List.concat_map places names) in
    let x = if identity order then x else permute ~by order x in
    let rec power e k = if k = 0 then 1 else e * power e (k - 1) in
    let rec step e k = if k = 0 then 0 else power e (k - 1) + step e (k - 1) in
    let merged n = power ext.(n) (count n ns) in
    (* A repeated name of one element keeps its first axis and drops the others
       by a map, where a reshape would guess which. *)
    let extra =
      let at = ref 0 in
      List.concat_map
        (fun n ->
          let k = List.length (places n) in
          let first = !at in
          at := !at + k;
          if k > 1 && ext.(n) = 1 then
            List.init (k - 1) (fun i -> first + 1 + i)
          else [])
        names
    in
    let x =
      if extra = [] then x
      else
        let r = Array.length (Prim.shape x) in
        Eval.mapped ~by
          (Iarray.of_list
             (List.filter (fun i -> not (mem i extra)) (List.init r Fun.id)))
          x
    in
    let x = Eval.reshape ~by (ints merged names) x in
    let range n =
      { M.start = 0; count = ext.(n); step = step ext.(n) (count n ns) }
    in
    Eval.move ~by (M.Slice (Iarray.of_list (List.map range names))) x

(* [x], of names [na], summed in [w] over the names [lone]: one reduction
   whose program casts each element to [w]. Its names are [na]'s others. *)
let summed (type v s w q d) ~by (w : (w, q) D.t) na lone
    (x : (v, s, d) Value.t) : (w, q, d) Value.t =
  let module P = Nx_kernel.Prog in
  let places = List.init (List.length na) Fun.id in
  let axes = List.filter (fun i -> mem (List.nth na i) lone) places in
  let dx = Prim.dtype x in
  let prog =
    match D.equal_witness dx w with
    | Some Type.Equal -> Prim.identity dx
    | None ->
        P.of_exprs ~ins:[| D.Any dx |]
          [| P.E.any (P.E.cast w (P.E.input 0 dx)) |]
  in
  let layout = Nx_array.Layout.contiguous (Iarray.of_array (Prim.shape x)) in
  fst
    (Eval.eval ~by
       (Value.Reduce
          {
            layout;
            axes = Iarray.of_list axes;
            prog;
            reductions = Value.[ Monoid (Sum, 0, w) ];
            loads = [| Plain x |];
            at = None;
          }))

(* [x] rounded once to [dt]: itself at [dt]. *)
let rounded (type v s w q d) ~by (dt : (v, s) D.t) (x : (w, q, d) Value.t) :
    (v, s, d) Value.t =
  match D.equal_witness (Prim.dtype x) dt with
  | Some Type.Equal -> x
  | None -> Eval.apply1 ~by Cast dt x

(* [x], of names [na], moved into the result's names [nr]. *)
let arranged ~by na nr x =
  let order = ints (fun nm -> index_of nm na) nr in
  if identity order then x else permute ~by order x

let einsum (type v s d) ~by ?sum ?(sizes = []) (p : Pattern.t)
    (xs : (v, s, d) Value.t list) : (v, s, d) Value.t =
  let k = List.length p.operands and n = List.length xs in
  if k > max_operands then
    invalid_argf
      "%s: %a has %d operands; einsum plans at most %d: contract parts in \
       separate einsums"
      by Pattern.pp p k max_operands;
  if n <> k then
    invalid_argf "%s: %a has %d operands but the list holds %d" by Pattern.pp p
      k n;
  let dt = Prim.dtype (List.hd xs) in
  if D.is D.Boolean dt then invalid_argf "%s: the operands are booleans" by;
  let label k = "x" ^ string_of_int (k + 1) in
  let ~extents:ext, ~operands, ~result, ~shape =
    Pattern.resolve ~by ~sizes ~label p
      (List.map (fun x -> (D.name dt, Prim.shape x)) xs)
  in
  let xs = Array.of_list xs in
  (* Each operand moved to its names, and the result's names to its layout, by
     {!Pattern.between}. *)
  let nms = Array.length p.names in
  let between src dst ~shape x =
    if plain src && plain dst then []
    else
      Pattern.between ~names:nms
        ~covered:(Array.length ext - nms)
        ext src dst ~shape x
  in
  let named l = List.map (fun n -> Pattern.Name n) l in
  let into i =
    let ns = List.nth operands i in
    between (List.nth p.operands i)
      (named (Array.to_list ns))
      ~shape:(extents ext ns)
      (Prim.shape xs.(i))
  in
  let flat = ints (Array.get ext) (Array.to_list result) in
  let mo = between (named (Array.to_list result)) p.result ~shape flat in
  let out x = moved ~by mo x in
  (* [out] of a value the einsum computed, over its memory. *)
  let fresh y = if mo = [] then y else Eval.owned ~by out y in
  (* Checked before the contractions, which read some operands each: one could
     consume a donation before a later one meets a dead operand. *)
  Array.iter (Prim.alive ~by) xs;
  let ns = Array.of_list (List.map Array.to_list operands) in
  let nr = Array.to_list result in
  let (D.Any w) = carried dt in
  (* The summed names each operand alone holds, summed in it first. *)
  let alone i =
    let rec elsewhere nm j =
      j < n && ((j <> i && mem nm ns.(j)) || elsewhere nm (j + 1))
    in
    List.filter (fun nm -> not (mem nm nr || elsewhere nm 0)) (uniq ns.(i))
  in
  let lone = Array.init n alone in
  let names i =
    List.filter (fun nm -> not (mem nm lone.(i))) (diagonal_names ns.(i))
  in
  (* Several contractions read the operands. *)
  let xs =
    if n > 2 && Array.exists Donate.is_handle xs then Array.map Donate.lent xs
    else xs
  in
  let summed_alone i x = summed ~by w (diagonal_names ns.(i)) lone.(i) x in
  (* Each operand, its diagonals taken and its lone names summed in [w]. *)
  let leaf i =
    let x = diagonals ~by ~ext ~moves:(into i) ns.(i) xs.(i) in
    if lone.(i) = [] then (names i, Value.Any x)
    else (names i, Value.Any (summed_alone i x))
  in
  if n = 1 then
    let x = diagonals ~by ~ext ~moves:(into 0) ns.(0) xs.(0) in
    (* A copy where nothing is summed: a product by one would turn [-0.] into
       [+0.] and a complex infinity's zero part into NaN. *)
    if lone.(0) = [] then
      Eval.eval ~by (Value.Copy (out (arranged ~by (names 0) nr x)))
    else
      Eval.owned ~by
        (fun y -> out (arranged ~by (names 0) nr y))
        (rounded ~by dt (summed_alone 0 x))
  else if n = 2 then fresh (pair ~by ?sum ~ext w dt nr flat (leaf 0) (leaf 1))
  else fresh (tree ~by ?sum ~ext p w dt (Array.init n names) nr flat leaf)

(* Chains *)

(* The product of the matrices [xs], one after another, in the order of
   fewest multiply-adds. Operand [i] holds the names [i] and [i + 1]; a 1-d
   first operand holds name [1] alone and a 1-d last one name [n] alone, the
   names they lack of extent 1. [work.(i).(j)] is the least work of the
   product of operands [i] to [j] and [cut.(i).(j)] the last operand of its
   left part, the first such where several tie: a product of parts [i..k] and
   [k+1..j] does [e(i) e(k+1) e(j+1)] multiply-adds. n³ steps for n
   operands. Each product but the last leaves its value in the accumulator,
   so the result rounds once. *)
let chain (type v s d) ~by (xs : (v, s, d) Value.t list) : (v, s, d) Value.t
    =
  let xs = Array.of_list xs in
  let n = Array.length xs in
  if n < 2 then invalid_argf "%s: %d operands; a chain needs two" by n;
  let dt = Prim.dtype xs.(0) in
  if D.is D.Boolean dt then invalid_argf "%s: the operands are booleans" by;
  let rank i = Prim.rank xs.(i) in
  let row = rank 0 = 1 and column = rank (n - 1) = 1 in
  Array.iteri
    (fun i x ->
      let r = rank i in
      let ends = (i = 0 || i = n - 1) && r = 1 in
      if r <> 2 && not ends then
        invalid_argf "%s: operand %d is %s %a; it must be a matrix%s" by i
          (D.name dt) pp_shape (Prim.shape x)
          (if i = 0 || i = n - 1 then " or a vector" else ""))
    xs;
  let present nm = not ((nm = 0 && row) || (nm = n && column)) in
  let names i = List.filter present [ i; i + 1 ] in
  let ext = Array.make (n + 1) 1 in
  Array.iteri
    (fun i x ->
      let s = Prim.shape x in
      List.iteri (fun k nm -> ext.(nm) <- s.(k)) (names i))
    xs;
  for i = 0 to n - 2 do
    let s = Prim.shape xs.(i) and s' = Prim.shape xs.(i + 1) in
    if s.(Array.length s - 1) <> s'.(0) then
      invalid_argf "%s: operands %d and %d, %a and %a: inner extents differ"
        by i (i + 1) pp_shape s pp_shape s'
  done;
  (* Checked before the products, which each consume their operands. *)
  Array.iter (Prim.alive ~by) xs;
  let work = Array.make_matrix n n 0 and cut = Array.make_matrix n n 0 in
  for len = 1 to n - 1 do
    for i = 0 to n - 1 - len do
      let j = i + len in
      (* The first split wins where every split's work saturates. *)
      work.(i).(j) <- max_int;
      cut.(i).(j) <- i;
      for k = i to j - 1 do
        let w =
          add
            (add work.(i).(k) work.(k + 1).(j))
            (mul ext.(i) (mul ext.(k + 1) ext.(j + 1)))
        in
        if w < work.(i).(j) then begin
          work.(i).(j) <- w;
          cut.(i).(j) <- k
        end
      done
    done
  done;
  let outer i j = List.filter present [ i; j + 1 ] in
  let shape ns = Array.of_list (List.map (Array.get ext) ns) in
  let (D.Any w) = carried dt in
  let rec value i j =
    if i = j then (names i, Value.Any xs.(i))
    else
      let k = cut.(i).(j) and ns = outer i j in
      let l = value i k and r = value (k + 1) j in
      (ns, Value.Any (pair ~by ~ext w w ns (shape ns) l r))
  in
  let k = cut.(0).(n - 1) and ns = outer 0 (n - 1) in
  pair ~by ~ext w dt ns (shape ns) (value 0 k) (value (k + 1) (n - 1))
