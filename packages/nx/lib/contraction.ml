(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Below a pattern a name is a number, [ext.(n)] its extent, and a value that
   holds one name an axis is written with the list of them. {!Pattern.between}
   moves each operand from its layout to such a value, carrying an axis of one
   element by a map; the kernel contracts the two; and the kernel's axes move
   into the result's layout. [init] moves the other way, from the result's
   layout to the kernel's axes. *)

module D = Nx_array.Dtype
module M = Nx_array.Move

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

let pp_shape = Prim.pp_shape

(* Names *)

let rec mem (n : int) = function [] -> false | x :: l -> x = n || mem n l

(* The place of [n] in [ns], which holds it. *)
let rec place (n : int) = function
  | [] -> raise Not_found
  | x :: ns -> if x = n then 0 else 1 + place n ns

(* [ns] less the names of [others]. *)
let rec without others = function
  | [] -> []
  | n :: ns ->
      if mem n others then without others ns else n :: without others ns

(* The axes of the names that [na], from its [i]th on, and [nb] both hold, in
   [a]'s order: of those [kept] holds where [batch], else of the others. *)
let rec pairs ~batch kept nb i = function
  | [] -> []
  | n :: na ->
      let l = pairs ~batch kept nb (i + 1) na in
      if mem n nb && mem n kept = batch then (i, place n nb) :: l else l

(* The contraction of a value of the names [na] by one of the names [nb]: the
   axes of the two that pair, and the names of the kernel's axes. A name both
   hold is a batch name where [kept] holds it, else summed. The kernel's axes
   are the batch names, then [a]'s free names, then [b]'s. *)
let lower na nb kept =
  let batch = pairs ~batch:true kept nb 0 na in
  let summed = pairs ~batch:false kept nb 0 na in
  let batch_names = List.map (fun (i, _) -> List.nth na i) batch in
  ( ~batch:(Iarray.of_list batch),
    ~contracting:(Iarray.of_list summed),
    ~kernel:(batch_names @ without nb na @ without na nb) )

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

(* The layout of an axis for each of [ns]. *)
let axes ns = List.map (fun n -> [ n ]) ns

(* Whether [l] is [axes ns]. *)
let rec plain (ns : int list) l =
  match (ns, l) with
  | [], [] -> true
  | n :: ns, [ n' ] :: l -> n = n' && plain ns l
  | _ -> false

(* [x], of the layout [l], as an axis for each of [ns], its names. *)
let apart ~by ext l ns x =
  if plain ns l then x else moved ~by (Pattern.between ext l (axes ns)) x

(* [y], a value just computed, of an axis for each of [ns], in the layout [l]
   over its own memory. *)
let laid ~by ext ns l y =
  if plain ns l then y
  else Eval.owned ~by (moved ~by (Pattern.between ext (axes ns) l)) y

let contract ~by ?sum ?(sizes = []) ?init dt (p : Pattern.t) a b =
  if D.is D.Boolean dt then invalid_argf "%s: the result's dtype is bool" by;
  exact_into ~by "a" dt a;
  exact_into ~by "b" dt b;
  match p.operands with
  | [ _; _ ] when p.plain ->
      let label k = if k = 0 then "a" else "b" in
      let operand x = (D.name (Prim.dtype x), Prim.shape x) in
      let ~extents:ext, ~operands, ~result =
        Pattern.resolve ~by ~sizes ~label p [ operand a; operand b ]
      in
      let la = List.nth operands 0 and lb = List.nth operands 1 in
      let na = List.concat la and nb = List.concat lb in
      let ~batch, ~contracting, ~kernel = lower na nb (List.concat result) in
      let addend = match init with None -> [] | Some i -> [ Value.Any i ] in
      Eval.numbered ~by (Any a :: Any b :: addend) @@ fun () ->
      let init =
        match init with
        | None -> None
        | Some i ->
            let i = init_to ~by (Pattern.shape ext result) i in
            Some (apart ~by ext result kernel i)
      in
      let a = apart ~by ext la na a and b = apart ~by ext lb nb b in
      let acc = carried dt in
      let y = Eval.contract ~by ?sum ~batch ~contracting ~acc dt a b init in
      laid ~by ext kernel result y
  | [ _; _ ] ->
      invalid_argf
        "%s: %a takes a diagonal or sums within one operand; use Nx.einsum" by
        Pattern.pp p
  | [ _ ] ->
      invalid_argf "%s: %a has one operand; use Nx.rearrange" by Pattern.pp p
  | operands ->
      invalid_argf "%s: %a has %d operands; use Nx.einsum" by Pattern.pp p
        (List.length operands)

(* The contraction in [acc] into [dt] of two values, each with its names, that
   keeps the names of [kept]: the kernel's value with its names. *)
let product (type d) ~by ?sum ~acc dt kept (na, (Value.Any a : d Value.any))
    (nb, (Value.Any b : d Value.any)) =
  let ~batch, ~contracting, ~kernel = lower na nb kept in
  (kernel, Eval.contract ~by ?sum ~batch ~contracting ~acc dt a b None)

(* Matrix products *)

(* The kernel's contraction at [a]'s dtype: the result's axes are the
   kernel's. *)
let along ~by ?sum ~batch ~contracting a b =
  let dt = Prim.dtype a in
  if D.is D.Boolean dt then invalid_argf "%s: the result's dtype is bool" by;
  Eval.contract ~by ?sum ~batch ~contracting ~acc:(carried dt) dt a b None

(* [a] and [b], of shapes [sa] and [sb], for a message. *)
let both a b sa sb =
  Format.asprintf "%s %a and %s %a"
    (D.name (Prim.dtype a))
    pp_shape sa
    (D.name (Prim.dtype b))
    pp_shape sb

(* [matmul] where the leading axes of [a] and [b], [la] and [lb], broadcast to
   [lead]. A leading axis is named by its place in [lead], and an operand holds
   it where it has the result's extent: an operand's unit axis drops, and no
   operand is broadcast. *)
let matmul_broadcast ~by ?sum lead la lb a b =
  let dt = Prim.dtype a in
  if D.is D.Boolean dt then invalid_argf "%s: the result's dtype is bool" by;
  let l = Array.length lead in
  (* The leading axes that an operand of those [lx] holds, from the [n]th on. *)
  let rec held lx n =
    let i = n - l + Array.length lx in
    if n = l then []
    else if i >= 0 && lx.(i) = lead.(n) then n :: held lx (n + 1)
    else held lx (n + 1)
  in
  let na = held la 0 and nb = held lb 0 in
  let ka = List.length na and kb = List.length nb in
  (* [x], of the leading axes [lx], without those of the [k] it holds, [ns],
     lacks. *)
  let only lx ns k x =
    let m = Array.length lx in
    if k = m then x
    else
      let last = List.init (Prim.rank x - m) (fun i -> m + i) in
      let axes = List.map (fun n -> n - l + m) ns @ last in
      Eval.mapped ~by (Iarray.of_list axes) x
  in
  let both = List.filter (fun n -> mem n nb) na in
  let batch = List.map (fun n -> (place n na, place n nb)) both in
  let rows, column = if Prim.rank a = 1 then ([], l) else ([ l ], l + 1) in
  let y =
    Eval.contract ~by ?sum ~batch:(Iarray.of_list batch)
      ~contracting:[| (ka + column - l, kb) |]
      ~acc:(carried dt) dt (only la na ka a) (only lb nb kb b) None
  in
  let kernel = both @ without nb na @ rows @ without na nb @ [ column ] in
  let rec in_order n = function
    | [] -> true
    | m :: l -> m = n && in_order (n + 1) l
  in
  if in_order 0 kernel then y
  else
    (* The result's axis [n] is the kernel's at [n]'s place in [kernel]. *)
    let order = Array.make (column + 1) 0 in
    let rec fill i = function
      | [] -> Iarray.of_array order
      | n :: ns ->
          order.(n) <- i;
          fill (i + 1) ns
    in
    Eval.owned ~by (Eval.move ~by (M.Permute (fill 0 kernel))) y

(* Whether shapes [s] and [t], of one rank, have the same leading axes, all
   but the last two, from [i] on. *)
let rec alike s t i =
  i >= Array.length s - 2 || (s.(i) = t.(i) && alike s t (i + 1))

(* The leading axes, aligned at their last, are batch axes where both operands
   hold the result's extent, and free axes of the operand that holds it
   otherwise. A 1-d [a] has no row and a 1-d [b] no column. *)
let matmul ~by ?sum a b =
  let sa = Prim.shape a and sb = Prim.shape b in
  let ra = Array.length sa and rb = Array.length sb in
  let both () = both a b sa sb in
  if ra = 0 || rb = 0 then invalid_argf "%s: an operand is 0-d; %s" by (both ());
  let k = sa.(ra - 1) and k' = if rb = 1 then sb.(0) else sb.(rb - 2) in
  if k <> k' then
    invalid_argf "%s: inner extents %d and %d differ; %s" by k k' (both ());
  if rb <= 2 || (ra = rb && alike sa sb 0) then
    along ~by ?sum
      ~batch:(Iarray.init (Int.max 0 (rb - 2)) (fun i -> (i, i)))
      ~contracting:[| (ra - 1, if rb = 1 then 0 else rb - 2) |]
      a b
  else
    let la = if ra <= 2 then [||] else Array.sub sa 0 (ra - 2) in
    let lb = Array.sub sb 0 (rb - 2) in
    match Prim.merge la lb with
    | Ok lead ->
        Eval.numbered ~by [ Any a; Any b ] @@ fun () ->
        matmul_broadcast ~by ?sum lead la lb a b
    | Error _ ->
        invalid_argf "%s: the leading axes do not broadcast; %s" by (both ())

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

(* The two values whose product is the last of the tree of fewest multiply-adds
   over the operands of names [ns], [leaf i] the [i]th, into the names [nr]:
   each is contracted in [w] and has its names, in the kernel's order so that
   none moves. *)
let halves ~by ~ext p w ns nr leaf =
  let n = Array.length ns in
  let split = order ~ext ~result:nr ns in
  let full = (1 lsl n) - 1 in
  if split.(full) = 0 then
    invalid_argf "%s: %a: every order holds a value of more than %d axes" by
      Pattern.pp p Nx_array.Layout.max_rank;
  (* The names that the result or an operand outside the set [s] holds. *)
  let needed s =
    let outside i ni = if (1 lsl i) land s = 0 then ni else [] in
    List.concat (nr :: Array.to_list (Array.mapi outside ns))
  in
  let rec value s =
    if s land (s - 1) = 0 then leaf (popcount (s - 1))
    else
      let l, r = parts s in
      let names, y = product ~by ~acc:(D.Any w) w (needed s) l r in
      (names, Value.Any y)
  and parts s =
    let l = value split.(s) in
    (l, value (s lxor split.(s)))
  in
  parts full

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
let diagonals ~by ~ext ns x =
  let names = diagonal_names ns in
  if List.length names = List.length ns then x
  else
    let axes = List.init (List.length ns) Fun.id in
    let places n = List.filter (fun i -> List.nth ns i = n) axes in
    let order = Iarray.of_list (List.concat_map places names) in
    let x = Eval.mapped ~by order x in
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
    let x = Eval.reshape ~by (Array.of_list (List.map merged names)) x in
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
    | Some Type.Equal -> P.identity dx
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
  let ~extents:ext, ~operands, ~result =
    Pattern.resolve ~by ~sizes ~label p
      (List.map (fun x -> (D.name dt, Prim.shape x)) xs)
  in
  (* Checked before the contractions, which read some operands each: one could
     consume a donation before a later one meets a dead operand. *)
  List.iter (Prim.alive ~by) xs;
  let layouts = Array.of_list operands and xs = Array.of_list xs in
  let ns = Array.map List.concat layouts and nr = List.concat result in
  let (D.Any w) = carried dt in
  (* The summed names each operand alone holds, summed in it first. *)
  let alone i ni =
    let rec elsewhere nm j =
      j < n && ((j <> i && mem nm ns.(j)) || elsewhere nm (j + 1))
    in
    List.filter (fun nm -> not (mem nm nr || elsewhere nm 0)) (uniq ni)
  in
  let lone = Array.mapi alone ns in
  let names i =
    List.filter (fun nm -> not (mem nm lone.(i))) (diagonal_names ns.(i))
  in
  (* Several contractions read the operands. *)
  let xs =
    if n > 2 && Array.exists Donate.is_handle xs then Array.map Donate.lent xs
    else xs
  in
  let diagonal i =
    diagonals ~by ~ext ns.(i) (apart ~by ext layouts.(i) ns.(i) xs.(i))
  in
  let summed_alone i = summed ~by w (diagonal_names ns.(i)) lone.(i) in
  if n = 1 then
    let x = diagonal 0 in
    (* A copy where nothing is summed: a product by one would turn [-0.] into
       [+0.] and a complex infinity's zero part into NaN. *)
    if lone.(0) = [] then
      let moves = Pattern.between ext (axes (names 0)) result in
      Eval.eval ~by (Value.Copy (moved ~by moves x))
    else laid ~by ext (names 0) result (rounded ~by dt (summed_alone 0 x))
  else
    (* Each operand, its diagonals taken and its lone names summed in [w]. *)
    let leaf i =
      let x = diagonal i in
      if lone.(i) = [] then (names i, Value.Any x)
      else (names i, Value.Any (summed_alone i x))
    in
    let l, r =
      if n = 2 then (leaf 0, leaf 1)
      else halves ~by ~ext p w (Array.init n names) nr leaf
    in
    let kernel, y = product ~by ?sum ~acc:(D.Any w) dt nr l r in
    laid ~by ext kernel result y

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
  let (D.Any w) = carried dt in
  (* The names two parts share are summed: none is kept. *)
  let rec value i j =
    if i = j then (names i, Value.Any xs.(i))
    else
      let l, r = parts i j in
      let names, y = product ~by ~acc:(D.Any w) w [] l r in
      (names, Value.Any y)
  and parts i j =
    let k = cut.(i).(j) in
    let l = value i k in
    (l, value (k + 1) j)
  in
  let l, r = parts 0 (n - 1) in
  snd (product ~by ~acc:(D.Any w) dt [] l r)
