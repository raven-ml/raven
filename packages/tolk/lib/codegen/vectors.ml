(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let rule = Pattern_matcher.rule

(* [List.map f l], if [f] is [Some] on each element. *)
let rec all f = function
  | [] -> Some []
  | x :: rest ->
      Option.bind (f x) (fun y -> Option.map (List.cons y) (all f rest))

(* The types whose elementwise operations are computed on vectors, the most
   lanes of one, and whether tolk fills vector registers itself: no compiler
   then makes vectors of what is computed lane by lane. *)
type t = { dtypes : Dtype.t list; lanes : int; fills : bool }

(* Weak types are those of addresses, which are computed lane by lane. *)
let v (ren : Renderer.t) =
  let dtypes =
    if ren.vector_lanes <= 1 then []
    else
      let emulated = Decomp_dtype.emulates ren in
      List.filter (fun dt -> not (emulated dt)) (Renderer.supported_dtypes ren)
  in
  { dtypes; lanes = ren.vector_lanes; fills = Renderer.fills_vectors ren }

(* Operands *)

(* The scalar every lane of [x] holds, if [x] expands one. *)
let splat x =
  if is Op.Expand x && shape (nth x 0) = [] then Some (nth x 0) else None

let is_scalar x = shape x = []

(* Sums of one place *)

(* The integers [xs], each the same terms and a constant, as one vector of [dt]:
   the terms in every lane plus the constants. *)
let sum_in_lanes dt xs =
  let parts x = List.partition is_literal (split_uop x Op.Add) in
  let constants, terms = List.split (List.map parts xs) in
  let constant cs =
    let plus sum c = Dtype.Value.(sum + vmin c) in
    let sum = List.fold_left plus (`Int Bigint.zero) cs in
    cast (const ~dtype:Weak_int (sum :> Dtype.const)) dt
  in
  let first = List.hd terms in
  if not (List.for_all (List.equal ( == ) first) terms) then None
  else
    let constants = stack (List.map constant constants) in
    match first with
    | [] -> Some constants
    | t :: ts -> Some O.(constants + cast (List.fold_left O.( + ) t ts) dt)

(* The lanes [x] holds in the flat order of its shape, if it is a view of values
   that move into a vector as a literal, memory or registers do: constants,
   loads, an accumulator's in register memory among them, lanes of vectors and
   elementwise operations, whose lanes are their own, through reshapes,
   expansions, which repeat their source's lanes, permutations, stacks and rows,
   which an index of the first axes alone picks. So do places, whatever computes
   them. [Codegen.index_lanes] walks the same views but stacks and rows, and
   indexes whatever they show, where these lanes are [None] for a value that
   does not move into a vector. *)
let rec lanes_of ~any x =
  match (op x, shape x) with
  | _, [] when any x || is_literal x || is Op.Load x || is Op.Index x ->
      Some [ x ]
  | _, [] -> None
  | Op.Reshape, _ -> lanes_of ~any (nth x 0)
  | Op.Stack, _ -> Option.map List.concat (all (lanes_of ~any) (src x))
  | Op.Expand, _ -> (
      match marg x with
      | Expand front when all_known front ->
          let copies = Helpers.prod (Lanes.sizes front) in
          let repeated l = List.concat (List.init copies (fun _ -> l)) in
          Option.map repeated (lanes_of ~any (nth x 0))
      | _ -> None)
  | Op.Permute, _ ->
      let permuted l =
        Lanes.permuted l (Lanes.sizes (shape (nth x 0))) (permute_arg x)
      in
      Option.map permuted (lanes_of ~any (nth x 0))
  | _, [ Int n ] when is_elementwise x ->
      Some (List.init n (fun k -> Lanes.at x [ k ]))
  | Op.Index, row
    when all_known (shape (nth x 0))
         && List.for_all is_literal (List.tl (src x)) ->
      let source = nth x 0 and is = List.tl (src x) in
      let n = Helpers.prod (Lanes.sizes row)
      and sizes = List.take (List.length is) (Lanes.sizes (shape source)) in
      let place at i size = (at * size) + Dtype.Value.to_int (vmax i) in
      let first = List.fold_left2 place 0 is sizes * n in
      let lanes l = List.take n (List.drop first l) in
      Option.map lanes (lanes_of ~any source)
  | _ -> None

(* Whether [x] is a place, a weak integer. A weak float has fractions to
   keep. *)
let is_place x = Dtype.equal (dtype x) Weak_int

(* Whether [x] is a boolean computed from places alone. Its lane is cheap to
   compute apart, so what reads a stack of such lanes is a vector whether or not
   they are one comparison ([mask]): the gates of a padding by rows are not. A
   comparison of values computed apart would be moved into the vector and
   out. *)
let compares_places x =
  let is_given s = is_place s || is_literal s in
  let gate u = is_elementwise u && not (is_given u) in
  let reads_places u = List.for_all (fun s -> gate s || is_given s) (src u) in
  Dtype.is_bool (dtype x)
  && gate x
  && List.for_all reads_places (toposort ~calls:Skip ~gate x)

(* The vector [x] is of [n] lanes in the flat order of its shape, if it holds
   them in order, through reshapes: an elementwise operation of [n] lanes, or a
   stack of [n] lanes of values that move into a vector ([lanes_of]). A load
   fills every lane that reads it, and a lane of a computed vector any lanes
   that read it, through a broadcast or a permutation: the vector is put
   together by a shuffle. A stack of lanes computed apart would be put together
   lane by lane. *)
let rec in_order vs n x =
  if is Op.Reshape x then in_order vs n (nth x 0)
  else if is_elementwise x && equal_shape (shape x) [ Int n ] then Some x
  else
    let any x = vs.fills && compares_places x in
    match lanes_of ~any x with
    | Some l when List.compare_length_with l n = 0 ->
        if is Op.Stack x && List.equal ( == ) l (src x) then Some x
        else Some (stack l)
    | _ -> None

(* What an operation of [n] lanes on vectors reads its source [x] as: the scalar
   it expands, the invalid value among them, or the vector of its lanes in
   order. Lanes that do not move into a vector are read as the scalar they all
   are, if they are one, as the flag that selects a run of a masked product. A
   repeated lane of a vector does move: the stack is a shuffle, where the scalar
   would leave the vector and be broadcast again. *)
let operand vs n x =
  if is_invalid (base x) then Some (base x)
  else
    match splat x with
    | Some c -> Some c
    | None when Dtype.mem (dtype x) vs.dtypes -> (
        match in_order vs n x with Some v -> Some v | None -> Lanes.uniform x)
    | None -> None

(* Whether an operation of [n] lanes on [operands] computes each lane once. A
   lane of a vector operation is its own, and a lane of a stack is its element:
   where a load fills several lanes and every other operand repeats them too,
   the lanes repeat, and computed apart each is computed once. So they do where
   every operand is a scalar. *)
let distinct_lanes n operands =
  let vectors = List.filter (fun x -> not (is_scalar x)) operands in
  List.exists (fun v -> not (is Op.Stack v)) vectors
  ||
  let lanes = Array.init n (fun i -> List.map (fun v -> nth v i) vectors) in
  let rec distinct i j =
    if i >= n then true
    else if j >= n then distinct (i + 1) (i + 2)
    else if List.equal ( == ) lanes.(i) lanes.(j) then false
    else distinct i (j + 1)
  in
  distinct 0 1

(* Operations *)

(* The widths of the vectors [n] lanes split into, more than [lanes]: vectors of
   [lanes] and a last of the rest. A rest of one lane would be computed apart,
   which made Clang's loop strength reduction take seconds: the last [lanes + 1]
   lanes are two vectors instead. *)
let split_widths lanes n =
  let k = n / lanes and r = n mod lanes in
  let whole k = List.init k (fun _ -> lanes) in
  if r = 1 then whole (k - 1) @ [ (lanes / 2) + 1; lanes - (lanes / 2) ]
  else if r = 0 then whole k
  else whole k @ [ r ]

(* The [w] lanes from lane [a] of the operand [x], a vector, or a scalar, which
   every lane reads. *)
let lanes_at x a w =
  if is_scalar x then x
  else
    let lane k =
      if is Op.Stack x then nth x (a + k) else Lanes.at x [ a + k ]
    in
    stack (List.init w lane)

(* The operation [b] of [n] lanes on [operands], in the vectors of [split_widths
   lanes n], as the stack of their lanes. *)
let split_lanes lanes b operands n =
  let chunk a w =
    let c = replace b ~src:(List.map (fun x -> lanes_at x a w) operands) in
    (a + w, List.init w (fun k -> Lanes.at c [ k ]))
  in
  let _, chunks = List.fold_left_map chunk 0 (split_widths lanes n) in
  stack (List.concat chunks)

(* The value [b] of places, each the same terms and a constant, as random bits
   are computed from a counter: the terms in every lane plus the constants. A
   compiler makes these vectors of the lanes computed apart, and instructions
   are selected for what they are given. The sum wraps as the cast does. *)
let counted vs b =
  let dt = dtype b and places = nth b 0 in
  let sums =
    let within v = Dtype.Value.(Dtype.min Int32 <= v && v <= Dtype.max Int32) in
    if Dtype.is_int dt then dt
    else if within (vmin places) && within (vmax places) then Int32
    else Int64
  in
  if vs.fills && is Op.Cast b && is_place places && Dtype.mem dt vs.dtypes then
    Option.bind (lanes_of ~any:is_place places) (sum_in_lanes sums)
    |> Option.map (fun sum -> reshape (cast sum dt) (shape b))
  else None

(* A source of lanes computed apart would be put together lane by lane, and
   lanes that repeat are computed once each apart. An operation of more than
   [vs.lanes] lanes is computed in vectors of them: Clang's time grows faster
   than the lanes of the vectors it puts together. *)
let on_vectors vs b =
  if not (is_elementwise b && Dtype.mem (dtype b) vs.dtypes) then None
  else
    let n = Helpers.prod (Lanes.sizes (shape b)) in
    match all (operand vs n) (src b) with
    | Some operands when n > 1 && distinct_lanes n operands ->
        let flat =
          if n > vs.lanes then split_lanes vs.lanes b operands n
          else replace b ~src:operands
        in
        Some (reshape flat (shape b))
    | _ -> None

let operation vs b =
  match counted vs b with Some _ as sum -> sum | None -> on_vectors vs b

(* Addresses *)

(* What lane [k] of an operation on vectors reads of its source [x]. *)
let lane k x =
  if is_invalid (base x) then base x
  else if is_scalar x then x
  else index x [ k ]

(* The operation on vectors that [u] is a lane of, and the lane. *)
let operation_lane u =
  match src u with
  | [ v; k ]
    when is Op.Index u && is Op.Const k && is_elementwise v && not (is_scalar v)
    ->
      Some (v, k)
  | _ -> None

(* Whether the lanes of the operation [v] on vectors are integers that differ by
   constants alone, as the places of an unrolled loop do: sums of scalars and
   constants, and their products by a constant. *)
let by_constants v =
  let gate u = is_elementwise u && not (is_scalar u) in
  let is_constants x = is Op.Stack x && List.for_all is_literal (src x) in
  let is_given x = gate x || is_scalar x || is_constants x in
  let is_linear u =
    match op u with
    | Op.Add | Op.Sub | Op.Neg | Op.Cast | Op.Bitcast -> true
    | Op.Mul -> List.exists is_literal (src u)
    | _ -> false
  in
  let differs u =
    Dtype.is_int (dtype u) && is_linear u && List.for_all is_given (src u)
  in
  List.for_all differs (toposort ~calls:Skip ~gate v)

(* The vectors that the address [e], computed on lanes down to its loads, reads
   at several lanes. A lane of a stack is the scalar put there, so what that
   reads counts too. Lanes that differ by constants alone don't: they simplify
   where they meet, as the two ends of a range's length do. *)
let folded e =
  let first = Tbl.create 16 and several = Tbl.create 16 in
  let seen = Tbl.create 16 in
  let rec read u =
    if not (Tbl.mem seen u) then begin
      Tbl.replace seen u ();
      match operation_lane u with
      | Some (v, k) -> (
          match Tbl.find_opt first v with
          | None ->
              Tbl.replace first v (k, lazy (by_constants v));
              List.iter (fun x -> read (lane k x)) (src v)
          | Some (k', apart) when k' == k || Lazy.force apart -> ()
          | Some _ -> Tbl.replace several v ())
      | None -> if is_elementwise u then List.iter read (src u)
    end
  in
  read e;
  several

(* The address [e] with each lane it reads of an elementwise operation on
   vectors computed as the operation on its sources' lanes, so that the accesses
   at a vector's lanes merge. An address that folds a vector's lanes, as one
   computed from their maximum, merges with no other: it reads the vector, whose
   lanes would be computed again one by one. *)
let address e =
  let folded = folded e and memo = Tbl.create 16 in
  let rec go u =
    match Tbl.find_opt memo u with
    | Some r -> r
    | None ->
        let r = computed u in
        Tbl.replace memo u r;
        r
  and computed u =
    match operation_lane u with
    | Some (v, _) when Tbl.mem folded v -> u
    | Some (v, k) -> go (replace v ~src:(List.map (lane k) (src v)))
    | None when is_elementwise u -> replace u ~src:(List.map go (src u))
    | None -> u
  in
  go e

let index vs b i =
  match shape i with
  | [ Int n ] when is_elementwise i ->
      let lane k = address (Lanes.at i [ k ]) in
      Some (index b [ stack (List.init n lane) ])
  | [] when vs.dtypes <> [] ->
      let a = address i in
      if a == i then None else Some (index b [ a ])
  | _ -> None

(* Constants *)

(* The boolean a constant is, if it is one. *)
let boolean u =
  let c = if is Op.Cast u then nth u 0 else u in
  if not (is Op.Const c) then None
  else match value c with `Bool b -> Some b | _ -> None

(* The selection [w] between [a] and [b] by the constants [picks], a lane each.
   A picked constant may be a bare weak literal, whose type the selection
   derived from its other branch ({!Uop_weak}): it takes the selection's type,
   which a stack of lanes does not derive, so that a bitcast of the stack reads
   lanes of that width and not of the literal's default int32. *)
let picked w a b picks =
  let lane i pick =
    let y = if pick then a else b in
    if is_scalar y then y else Lanes.at y [ i ]
  in
  Uop_weak.commit_weak_consts
    (stack (List.mapi lane picks))
    (if weak w then None else Some (dtype w))

(* The elementwise operation [x] with each scalar it reads in every lane read as
   the scalar. *)
let on_scalars x =
  if not (List.exists (fun s -> Option.is_some (splat s)) (src x)) then None
  else
    let scalar s = Option.value (splat s) ~default:s in
    let x' = replace x ~src:(List.map scalar (src x)) in
    Some (if is_scalar x' then mop x' (Expand (shape x)) else x')

let bits_of_lanes x =
  let of_ s =
    if is Op.Bitcast s && is_scalar s && not (is_literal s) then Some (nth s 0)
    else None
  in
  match all of_ (src x) with
  | Some (first :: rest as lanes)
    when List.for_all (fun l -> Dtype.equal (dtype l) (dtype first)) rest ->
      Some (bitcast (stack lanes) (dtype x))
  | _ -> None

let pm_constants =
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.op ~name:"w" Op.Where) (fun m ->
            let w = m "w" in
            match src w with
            | [ c; a; b ] when is Op.Stack c ->
                Option.map (picked w a b) (all boolean (src c))
            | _ -> None);
        rule (Upat.v ~op:Op.Set.elementwise ~name:"x" ()) (fun m ->
            on_scalars (m "x"));
        (* An operation that reads a constant as a scalar may fold to it, which
           is then the value of every lane. *)
        rule
          (Upat.op Op.Index ~src:[ Upat.var "x"; Upat.wild ])
          (fun m ->
            let x = m "x" in
            if is_scalar x && is_literal x then Some x else splat x);
        rule (Upat.op Op.Store ~name:"s") (fun m ->
            let s = m "s" in
            match src s with
            | at :: x :: gate ->
                let lanes c = stack (List.init (max_numel x) (fun _ -> c)) in
                let written c = replace s ~src:(at :: lanes c :: gate) in
                Option.map written (splat x)
            | _ -> None);
      ])

(* Transposes

   Columns of the same rows are computed together by the interleave network of
   an in-register transpose, each step a stack of lanes of two vectors, which a
   target computes as one shuffle. The [c] rows of [u] lanes are cut into pieces
   of [p] lanes, 16 bytes, the width within which every vector instruction set
   interleaves (SSE's and AVX's [unpck], NEON's [zip]): wider, a zip crosses
   AVX's halves and costs more than the gather. For each piece, the [c] pieces'
   [p] columns are computed by the network on [n] vectors, the least of [c] and
   [p]. Piece [j] of each block of [p] rows is concatenated with pieces [p + j],
   [2p + j], ..., so that block [b] of [y_j] is piece [bp + j]; fewer rows than
   [p] are one block, a piece each. Then [log2 n] stages zip [z_j] with [z_(j +
   n/2)] within blocks of [p] lanes, their low halves' lanes then their high
   halves' making [z_2j] and [z_(2j+1)]. Column [t] of the piece is [z_t], or,
   of fewer rows than [p], [c] lanes of [z_(tc/p)], which holds [p/c] columns
   one after another: 4 rows of 16 bytes end as 4 vectors of 4 columns. [c] and
   [u] are powers of two and [c > 2]. Vectors are concatenated two at a time,
   and pieces by the lanes of their rows, not of the pieces: two pieces are one
   shuffle of two rows, which cuts neither. Gathered lane by lane, each column
   took a target an insertion or a broadcast and a blend per lane. The lanes
   move and are never computed. *)

(* Lane [k] of each of the vectors [rows], of [width] lanes, read at the literal
   [at]. *)
type column = { rows : Ops.t list; width : int; k : int; at : Ops.t }

let piece_lanes row = min (max_numel row) (16 / Dtype.itemsize (dtype row))

(* The column of rows the network transposes that [lanes] are, if they are
   one. *)
let column lanes =
  let lane x =
    match src x with
    | [ row; at ] when is Op.Index x && is_literal at -> (
        match shape row with
        | [ Int width ] ->
            Some (row, width, Dtype.Value.to_int (vmax at), dtype row)
        | _ -> None)
    | _ -> None
  in
  match all lane lanes with
  | None | Some [] -> None
  | Some ((row, width, k, dt) :: _ as read) ->
      let alike (_, width', k', dt') =
        width' = width && k' = k && Dtype.equal dt' dt
      in
      let rows = List.map (fun (row, _, _, _) -> row) read in
      let distinct = List.compare_lengths (dedup_nodes rows) rows = 0 in
      let pow2 n = n > 0 && n land (n - 1) = 0 in
      let c = List.length rows and p = piece_lanes row in
      if
        List.for_all alike read && distinct && pow2 c && pow2 width && c > 2
        && p >= 2
      then Some { rows; width; k; at = nth (List.hd lanes) 1 }
      else None

(* [l] in lists of [n], the last of those left. *)
let rec split n = function
  | [] -> []
  | l -> List.take n l :: split n (List.drop n l)

(* The columns of the same rows that the stack [s] is, one after another: a
   vector of two axes, as the lanes of a step of a sum beside an output's, holds
   several. The first ends where the lanes' index changes or its first row
   returns, and the others are as high. *)
let stacked s =
  let lanes = if is Op.Stack s then src s else [] in
  let reads x = is Op.Index x && List.compare_length_with (src x) 2 = 0 in
  let height =
    match lanes with
    | x :: rest when reads x ->
        let same y = reads y && nth y 1 == nth x 1 && nth y 0 != nth x 0 in
        1 + List.length (List.take_while same rest)
    | _ -> 1
  in
  match all column (split height lanes) with
  | Some (c :: cs)
    when List.for_all (fun d -> List.equal ( == ) c.rows d.rows) cs ->
      Some (c, List.map (fun d -> d.k) (c :: cs))
  | _ -> None

(* [x] and its lanes, [lane x i] being lane [i]. *)
let with_lanes ~lane x = (x, List.init (max_numel x) (lane x))

(* The lanes of vectors in order, two vectors' at a time, each vector given with
   its lanes: those of a piece are its row's, so that two pieces are joined by
   one shuffle, with none to cut them from their rows. *)
let rec concat ~lane = function
  | [ (x, _) ] -> x
  | xs ->
      let n = List.length xs / 2 in
      let lanes = function
        | [ (_, lanes) ] -> lanes
        | xs -> snd (with_lanes ~lane (concat ~lane xs))
      in
      stack (lanes (List.take n xs) @ lanes (List.drop n xs))

(* The [p] columns of [pieces], vectors of [p] lanes with their lanes. *)
let transposed ~lane p pieces =
  let c = Array.length pieces in
  let n = min c p and blocks = max 1 (c / p) in
  let y j = concat ~lane (List.init blocks (fun b -> pieces.((b * p) + j))) in
  let zip x y half =
    let pair b t =
      let i = (b * p) + (half * p / 2) + t in
      [ lane x i; lane y i ]
    in
    let block b = List.concat (List.init (p / 2) (pair b)) in
    stack (List.concat (List.init blocks block))
  in
  let stage z =
    Array.init n (fun j -> zip z.(j / 2) z.((j + n) / 2) (j mod 2))
  in
  let rec stages m z = if m >= n then z else stages (2 * m) (stage z) in
  let z = stages 1 (Array.init n y) in
  let held = p / n in
  let column t =
    let first = t mod held * c in
    if held = 1 then z.(t)
    else stack (List.init c (fun i -> lane z.(t / held) (first + i)))
  in
  Array.init p column

(* Lane [i] of [x], indexed as the column [c] indexes its rows: an index by a
   bare constant into a stack is that stack's source. *)
let lane_like c x i =
  let at = const_like c.at (`Int (Bigint.of_int i)) in
  Ops.v Op.Index ~src:[ x; at ]

(* Every column of the rows of [c]. *)
let columns c =
  let lane = lane_like c in
  let p = piece_lanes (List.hd c.rows) and rows = Array.of_list c.rows in
  let piece q x =
    if p = c.width then with_lanes ~lane x
    else
      let lanes = List.init p (fun t -> lane x ((q * p) + t)) in
      (stack lanes, lanes)
  in
  let transposed_piece q = transposed ~lane p (Array.map (piece q) rows) in
  Array.concat (List.init (c.width / p) transposed_piece)

let transposes sink =
  let stacks =
    List.filter_map
      (fun s -> Option.map (fun c -> (s, c)) (stacked s))
      (toposort ~calls:Skip sink)
  in
  let together (_, stacks) =
    match stacks with
    | [] | [ (_, (_, [ _ ])) ] -> []
    | (_, (c, _)) :: _ ->
        let columns = columns c in
        let lane = lane_like c in
        let column k = with_lanes ~lane columns.(k) in
        let built ks = concat ~lane (List.map column ks) in
        List.map (fun (s, (_, ks)) -> (s, built ks)) stacks
  in
  let rows (_, (c, _)) = c.rows in
  match
    List.concat_map together (Helpers.group_by rows (List.equal ( == )) stacks)
  with
  | [] -> sink
  | subs -> substitute ~calls:Skip ~pass:Fixed_point sink subs

(* Masks *)

let compares x = Op.Set.mem (op x) (Op.Set.of_list Op.[ Cmplt; Cmpeq; Cmpne ])

(* The comparison of vectors that the scalars [xs] are the lanes of. *)
let compared xs =
  let first = List.hd xs in
  let alike x =
    op x = op first && Dtype.equal (dtype (nth x 0)) (dtype (nth first 0))
  in
  let side k =
    let ys = List.map (fun x -> nth x k) xs in
    let y = List.hd ys in
    if List.for_all (( == ) y) ys then Some y else sum_in_lanes (dtype y) ys
  in
  if
    not
      (List.for_all compares xs && List.for_all alike xs
      && Dtype.is_int (dtype (nth first 0)))
  then None
  else
    match (side 0, side 1) with
    | Some x, Some y when not (is_scalar x && is_scalar y) ->
        Some (replace first ~src:[ x; y ])
    | _ -> None

(* The booleans [xs] as a vector, those of a half that are not one comparison
   apart, if 4 of them are one. *)
let rec mask xs =
  let n = List.length xs in
  match compared xs with
  | Some _ as m when n >= 4 -> m
  | _ when n < 8 -> None
  | _ -> (
      let lanes xs = function
        | Some m -> List.init (List.length xs) (fun k -> Lanes.at m [ k ])
        | None -> xs
      in
      let low, high = (List.take (n / 2) xs, List.drop (n / 2) xs) in
      match (mask low, mask high) with
      | None, None -> None
      | l, h -> Some (stack (lanes low l @ lanes high h)))

let masks sink =
  let nodes = toposort ~calls:Skip sink in
  let apart = Tbl.create 64 in
  let note u =
    if not (is Op.Stack u) then
      List.iter (fun x -> if compares x then Tbl.replace apart x ()) (src u)
  in
  List.iter note nodes;
  let whole s =
    let is_apart x = Tbl.mem apart x in
    if
      (not (is Op.Stack s && Dtype.is_bool (dtype s)))
      || List.exists is_apart (src s)
    then None
    else Option.map (fun m -> (s, m)) (mask (src s))
  in
  match List.filter_map whole nodes with
  | [] -> sink
  | subs -> substitute ~calls:Skip ~pass:Fixed_point sink subs
