(* Drawn kernels, compiled to the host's instructions and run on it: each writes
   what the interpreter computes node by node, and its registers are allocated
   as Allocation checks. The interpreter holds no registers, and Exp2, Log2 and
   Sin are right within a bound, so no kernel here has them. *)

open Windtrap
open Tolk
open Gen

(* A kernel of rows stores values that a small grammar draws over what its
   buffers hold, its own outputs included. *)

let of_int dt n = Dtype.truncate dt (`Int (Bigint.of_int n))
let of_float dt x = Dtype.truncate dt (`Float x)
let like x n = Shape.const_like x (of_int (Ops.dtype x) n :> Dtype.const)
let float_like x v = Shape.const_like x (`Float v)
let alu op x ys = Ops.alu x op ys
let is_float = Dtype.is_float
let is_bool = Dtype.is_bool
let bytes = Dtype.itemsize
let floats = Dtype.[ Float32; Float64; Float16; Bfloat16 ]
let types = (Dtype.Bool :: Dtype.ints) @ floats
let buffer slot dt n = Shape.param ~shape:[ Int n ] slot dt
let outputs = 2

(* Slots are numbered by what they hold: the outputs, then for each size a
   buffer of each type. *)
type size = Rows | Width | Terms | Cells | Row_terms | Term_cells | Table

let sizes = [ Rows; Width; Terms; Cells; Row_terms; Term_cells; Table ]

let rec all = function
  | [] -> constant []
  | g :: gs -> map (fun (x, xs) -> x :: xs) (pair g (all gs))

let index_of x xs = Option.get (List.find_index (fun y -> y = x) xs)

(* Where a value is computed: the elements it may read, each a size and a place,
   which count the trips of the loops around it, and [own], what the kernel's
   outputs hold where it stores. A [summed] value is one that floats of 32 bits
   sum in any order without rounding: few bits, near 1. The buffers of a
   [special] kernel hold NaNs, infinities and [-0.] too. *)
type at = {
  length : size -> int;
  places : (size * Ops.t) list;
  own : Ops.t list;
  summed : bool;
  special : bool;
}

let read at dt size place =
  let k = (index_of size sizes * List.length types) + index_of dt types in
  Ops.index (buffer (outputs + k) dt (at.length size)) [ place ]

let specials = [ nan; infinity; neg_infinity; -0.; 0.5 ]

let near at x =
  let whole = map (like x) (of_list [ 0; 1; -1; 2; 3; 7; 100; 127; 255 ]) in
  if at.special && is_float (Ops.dtype x) then
    one_of [ whole; map (float_like x) (of_list specials) ]
  else whole

(* What a loaded place selects of a table, and 0 past its end. *)
let looked_up at dt (size, place) =
  let k = read at Dtype.Int32 size place in
  let bits = Ops.bitcast k Uint32 in
  let inside = Ops.lt bits (like bits (at.length Table)) in
  read at dt Table (Shape.valid k inside)

(* An element at another place than the loops count: in reverse, around the end,
   each twice, or 0 before the first. *)
let displaced at dt (size, place) =
  let n = at.length size in
  let+ by = int_range 1 3
  and+ move =
    of_list
      Ops.O.
        [
          (fun _ -> int Stdlib.(n - 1) - place);
          (fun by -> alu Mod (place + int by) [ int n ]);
          (fun _ -> alu Div place [ int 2 ]);
          (fun by -> Shape.valid (place - int by) (place >= int by));
        ]
  in
  read at dt size (move by)

let leaf at dt =
  let place = of_list at.places in
  let count =
    let is_few (size, _) = at.length size <= 40 in
    let sums = at.summed && is_float dt in
    of_list (if sums then List.filter is_few at.places else at.places)
  in
  let own = List.filter (fun u -> Ops.dtype u = dt) at.own in
  frequency
    ([
       (6, map (fun (size, place) -> read at dt size place) place);
       (1, bind place (displaced at dt));
       (1, map (fun (_, place) -> Ops.cast place dt) count);
       (1, map (looked_up at dt) place);
     ]
    @ if own = [] then [] else [ (4, of_list own) ])

(* [x], and 1 for a NaN and [0.] for [-0.]. A maximum may be either of a NaN and
   another value, or of two zeros, and the bits of a computed NaN are the
   processor's. *)
let settled x = Ops.where (Ops.eq x x) (Ops.add x (like x 0)) (like x 1)

(* The float [x] towards zero, the nearest of [dt] past its bounds and 0 for a
   NaN: a conversion states its result within the bounds alone. *)
let truncated dt x =
  let x = if bytes (Ops.dtype x) = 2 then Ops.cast x Float32 else x in
  let least, most = Dtypes.int_bounds dt in
  let bound n = float_like x (Bigint.to_float n) in
  let edge n = Ops.const ~dtype:dt (`Int n) in
  let is_nan = Ops.ne x x and low = Ops.lt x (bound least) in
  let below = Ops.lt x (bound (Bigint.add most Bigint.one)) in
  let outside = alu Or (alu Or is_nan [ low ]) [ Ops.logical_not below ] in
  let held = Ops.cast (Ops.where outside (like x 0) x) dt in
  Ops.where is_nan (edge Bigint.zero)
    (Ops.where low (edge least) (Ops.where below held (edge most)))

(* A constant of another type, converted. *)
let converted at dt =
  let is_summed = at.summed && is_float dt in
  let of_floats =
    let rounded = if is_summed then [] else [ 3.7 ] in
    map (fun x -> `Float x) (of_list (rounded @ [ -1.5; 100. ] @ specials))
  in
  let of_ints =
    (* The most of an unsigned type. *)
    let most = if is_summed then [] else [ -1 ] in
    map (fun n -> `Int (Bigint.of_int n)) (of_list (most @ [ 0; 1; 100; 255 ]))
  in
  let others = List.filter (( <> ) dt) in
  let* from =
    frequency [ (3, of_list (others floats)); (1, of_list (others types)) ]
  in
  let+ c =
    if is_float from then of_floats
    else if is_bool from then map (fun b -> `Bool b) bool
    else of_ints
  in
  Ops.cast (Ops.const ~dtype:from (Dtype.const from c)) dt

let rec value at depth dt =
  if depth = 0 then leaf at dt
  else if is_bool dt then condition at (depth - 1)
  else
    let operand = value at (depth - 1) dt in
    let binary op = map (fun (x, y) -> alu op x [ y ]) (pair operand operand) in
    let by op ns =
      let+ x = operand and+ n = of_list ns in
      alu op x [ like x n ]
    in
    let any =
      [
        (2, leaf at dt);
        (3, binary Add);
        (2, binary Sub);
        (4, selection at depth dt);
        (3, cast at depth dt);
        (2, converted at dt);
      ]
    in
    let last = Dtype.bitsize dt - 1 in
    let shifted op =
      map
        (fun (x, y) -> alu op x [ alu And y [ like y last ] ])
        (pair operand operand)
    in
    let whole =
      [
        (2, binary Max);
        (2, binary Mul);
        (2, bind (of_list Op.[ And; Or; Xor ]) binary);
        (2, by Xor [ -1; 3 ]);
        (1, by And [ 7; 127 ]);
        (2, by Shl [ 0; 1; 3; last ]);
        (2, by Shr [ 0; 1; 3; last ]);
        (2, bind (of_list Op.[ Shl; Shr ]) shifted);
        (2, by Truncdiv [ 1; 2; 3; 7; 10; 16; 100 ]);
        (1, by Truncmod [ 3; 8 ]);
        (2, bind (of_list Op.[ Truncdiv; Truncmod; Div; Mod ]) binary);
        (2, bits at depth dt);
      ]
    in
    let real =
      let bound x =
        let is_whole = depth = 1 && not (at.special || List.memq x at.own) in
        if is_whole then x else settled x
      in
      let greater (x, y) = alu Max (bound x) [ bound y ] in
      let factor = if at.summed then leaf at dt else operand in
      let factors = pair factor factor in
      [
        (2, map greater (pair operand operand));
        (2, map (fun (x, y) -> Ops.mul x y) factors);
        ( 2,
          let+ x, y = factors and+ z = operand in
          alu Mulacc x [ y; z ] );
      ]
      @
      if at.summed then []
      else
        [
          (2, binary Fdiv);
          (2, map (fun x -> alu Sqrt x []) operand);
          (2, bits at depth dt);
        ]
    in
    frequency (any @ if is_float dt then real else whole)

(* A value of another type, converted: one of few bits, where floats are
   summed. *)
and cast at depth dt =
  let from =
    if is_float dt && at.summed then Dtype.Bool :: Int8 :: floats else types
  in
  let depth = if is_float dt && at.summed then 0 else depth - 1 in
  let* from = of_list from in
  let+ x = value at depth from in
  if is_float from && not (is_float dt) then truncated dt x else Ops.cast x dt

(* The bits of a value of another type. *)
and bits at depth dt =
  let alike from = from <> dt && bytes from = bytes dt && not (is_bool from) in
  let* from = of_list (List.filter alike types) in
  let+ x = value at (depth - 1) from in
  Ops.bitcast (if is_float from then settled x else x) dt

and selection at depth dt =
  let* x = value at (depth - 1) dt in
  let+ gate = condition at (depth - 1)
  and+ y = one_of [ value at (depth - 1) dt; near at x ]
  and+ swapped = bool in
  if swapped then Ops.where gate y x else Ops.where gate x y

(* A comparison: of a count, which lanes know, with a constant or another count,
   of a row's element, which each trip of a row finds again, or of any value. Or
   a truth value that a buffer holds, or what others combine to. *)
and condition at depth =
  let compared x =
    let some =
      if at.special && is_float (Ops.dtype x) then near at x
      else map (like x) (int_range 0 4)
    in
    let ops = if is_bool (Ops.dtype x) then [] else [ Op.Cmplt ] in
    let+ op = of_list (ops @ Op.[ Cmpne; Cmpeq ]) and+ y = some in
    alu op x [ y ]
  in
  let count = bind (of_list at.places) (fun (_, place) -> compared place) in
  let counts =
    let place = map snd (of_list at.places) in
    map (fun (x, y) -> Ops.lt x y) (pair place place)
  in
  let flag = compared (read at Dtype.Uint8 Rows (List.assoc Rows at.places)) in
  let other =
    bind (of_list types) (fun dt -> bind (value at depth dt) compared)
  in
  let combined () =
    let inner = condition at (depth - 1) in
    one_of
      [
        (let+ op = of_list Op.[ And; Or; Xor; Cmpeq ]
         and+ x, y = pair inner inner in
         alu op x [ y ]);
        map Ops.logical_not inner;
        selection at depth Dtype.Bool;
      ]
  in
  frequency
    ([ (2, count); (1, counts); (4, flag); (2, other); (1, leaf at Bool) ]
    @ if depth > 0 then [ (2, combined ()) ] else [])

type contents = (int * Dtype.value array) list

type kernel = {
  sink : Ops.t;
  vars : (string * int) list;
  buffers : contents;
  computed : unit -> contents;
      (** What the interpreter leaves in the buffers. *)
}

let written ?(vars = []) ~buffers sink () =
  let after = List.map (fun (slot, a) -> (slot, Array.copy a)) buffers in
  let write (slot, i, v) = (List.assoc slot after).(i) <- v in
  let vars = List.map (fun (n, v) -> (n, Dtype.Value.of_int v)) vars in
  List.iter write (Interpreter.writes ~vars ~buffers sink);
  after

let named name effects = Ops.sink ~kernel:(Ops.kernel_info ~name ()) effects

(* Small integers in each buffer of [sink], the bounds of its type and their
   neighbours, and what else a [special] kernel's floats hold. *)
let filled ?(special = false) sink =
  let params = List.filter (Ops.is Op.Param) (Ops.toposort ~calls:Skip sink) in
  let elements u =
    let dt = Ops.dtype u in
    let low, high = if Dtype.is_unsigned dt then (0, 18) else (-6, 18) in
    let whole = map (of_int dt) (int_range low high) in
    let element =
      if is_bool dt then map (fun b -> `Bool b) bool
      else if special && is_float dt then
        frequency [ (3, whole); (1, map (of_float dt) (of_list specials)) ]
      else if is_float dt then whole
      else
        let least, most = Dtypes.int_bounds dt in
        let edges = Bigint.[ least; succ least; pred most; most ] in
        let edge = map (fun n -> Dtype.truncate dt (`Int n)) (of_list edges) in
        frequency [ (11, whole); (1, edge) ]
    in
    let elements = array ~size:(Gen.constant (Shape.max_numel u)) element in
    map (fun a -> ((Ops.param_arg_of u).slot, a)) elements
  in
  all
    (List.map elements (List.filter (fun u -> Shape.max_shape u <> []) params))

(* How the loops of rows and of their elements end: at once, one within the
   other, or with a loop of elements for each store. Such a loop may read what a
   loop before it stores, as it was: two that each read what the other stores
   have no order ({!Order.loads_first}). *)
type loops = Together | Nested | Apart

(* What the stores share: anything, one reduction that each reads, one of
   another reduction, or the loop over the terms, a float's sum beside another
   reduction. *)
type form = Any | Shared | Nested_sums | Beside

let kernel_of form =
  let* special = bool in
  (* One kernel in 24 has a long row, or many terms. *)
  let* rows, width, parts =
    let small =
      triple (int_range 1 4)
        (of_list [ 1; 2; 3; 5; 7; 8; 9; 16; 17; 33 ])
        (of_list
           [
             [ 2 ];
             [ 3 ];
             [ 4 ];
             [ 9 ];
             [ 16 ];
             [ 33 ];
             [ 40 ];
             [ 2; 8 ];
             [ 3; 11 ];
           ])
    in
    (* Terms that blocks of at most 256 do not divide. *)
    let long =
      triple (int_range 1 2) (int_range 1 3)
        (of_list [ [ 257 ]; [ 515 ]; [ 7; 43 ] ])
    in
    if form = Beside then long
    else
      frequency
        [ (23, small); (1, of_list [ (2, 515, [ 2 ]); (2, 3, [ 515 ]) ]) ]
  in
  let terms = List.fold_left ( * ) 1 parts in
  let length = function
    | Rows -> rows
    | Width -> width
    | Terms -> terms
    | Cells -> rows * width
    | Row_terms -> rows * terms
    | Term_cells -> terms * width
    | Table -> 13
  in
  let* loops = of_list [ Together; Nested; Apart ] in
  let axis_type =
    if loops = Together then Ops.Axis_type.Weak else Ops.Axis_type.Loop
  in
  let range axis n = Ops.range ~axis_type (Int n) [ axis ] in
  let i = range 0 rows and j = range 1 width in
  let row_of n place = Ops.O.((i * Ops.int n) + place) in
  let cell = row_of width j in
  let* types =
    let numbers = List.filter (Fun.negate is_bool) types in
    match form with
    | Shared -> map (fun dt -> [ dt; dt ]) (of_list numbers)
    | Nested_sums -> map (fun dt -> [ dt ]) (of_list Dtype.ints)
    | Beside ->
        let+ sum = of_list Dtype.[ Float32; Float64 ]
        and+ dt = of_list numbers in
        [ sum; dt ]
    | Any ->
        let* dt = of_list types in
        one_of
          [
            constant [ dt ];
            constant [ dt; dt ];
            map (fun other -> [ dt; other ]) (of_list types);
          ]
  in
  let out slot dt = Ops.index (buffer slot dt (rows * width)) [ cell ] in
  let outs = List.mapi out types in
  let own = List.map (fun o -> Ops.load o []) outs in
  (* A row that the run names. *)
  let* at_row = int_range 0 (rows - 1) and+ names = int_range 0 3 in
  let row =
    Ops.variable "row" (Dtype.Value.of_int 0) (Dtype.Value.of_int (rows - 1))
  in
  let here = [ (Cells, cell); (Width, j); (Rows, i) ] in
  let places = if names = 0 then here @ [ (Rows, row) ] else here in
  let outer = { length; places; own; summed = false; special } in
  (* The terms: of two loops, or of one, whose length a row may hold or the run
     name. *)
  let* counted =
    if form = Beside then constant `Fixed else of_list [ `Fixed; `Held; `Named ]
  and+ trips = int_range 0 (List.hd parts) in
  let ks =
    let along trips = [ Ops.range ~axis_type:Weak (Sym trips) [ 2 ] ] in
    match (parts, counted) with
    | [ n ], `Held when n > 3 ->
        let trips = read outer Int32 Rows i in
        along (Ops.cast (alu And trips [ like trips 3 ]) Weak_int)
    | [ n ], `Named ->
        let bound = Dtype.Value.of_int in
        along (Ops.variable "trips" (bound 0) (bound n))
    | _ -> List.mapi (fun a n -> Ops.range (Int n) [ 2 + a ]) parts
  in
  let k =
    List.fold_left2
      (fun k n r -> Ops.O.((k * Ops.int n) + r))
      (List.hd ks) (List.tl parts) (List.tl ks)
  in
  let reduction ?(within = []) outer dt =
    let places =
      [
        (Row_terms, row_of terms k);
        (Term_cells, Ops.O.((k * int width) + j));
        (Terms, k);
        (Cells, cell);
        (Rows, i);
      ]
    in
    (* A reduction is no float of few bits. *)
    let own =
      if is_float dt then List.filter (Ops.is Op.Load) outer.own else outer.own
    in
    let inner = { outer with places; own; summed = true } in
    let reduce term op = Ops.reduce term op ks in
    let* depth = int_range 0 2 in
    let least = map (fun term -> reduce (settled term) Op.Max) in
    if not (is_float dt) then
      let+ term = value inner depth dt and+ op = of_list Op.[ Add; Mul; Max ] in
      reduce (List.fold_left Ops.add term within) op
    else
      (* A sum of [-0.] alone is either zero. *)
      let sum = map (fun term -> Ops.add (reduce term Op.Add) (like term 0)) in
      let term =
        if bytes dt > 2 then value inner depth dt
        else
          (* A float of 16 bits sums few bits without rounding. *)
          let few x = Ops.cast (alu And x [ like x 3 ]) dt in
          map few (value inner depth Uint8)
      in
      let greatest = least (value inner depth dt) in
      (* Hundreds of terms round in 16 bits, in whatever order. *)
      if bytes dt = 2 && terms > 80 then greatest
      else one_of [ sum term; greatest ]
  in
  let side outer dt =
    let whole = bind (int_range 1 4) (fun depth -> value outer depth dt) in
    let reduced =
      let+ x = reduction outer dt and+ y = value outer 1 dt in
      Ops.add x y
    in
    if is_bool dt then whole else frequency [ (3, whole); (2, reduced) ]
  in
  (* What a loop reads of the kernel's outputs, a loop before it may read. *)
  let common =
    let own = if loops = Apart then List.take 1 own else own in
    let outer = { outer with own } in
    let one = reduction outer and dt = List.hd types in
    match (form, List.filter (Fun.negate is_bool) types) with
    | Beside, _ | Any, [] -> constant []
    | Any, dts ->
        one_of [ constant []; map List.singleton (bind (of_list dts) one) ]
    | Shared, _ -> map List.singleton (one dt)
    | Nested_sums, _ ->
        let* within = one dt in
        map List.singleton (reduction ~within:[ within ] outer dt)
  in
  let store common outer n out =
    let later u = List.exists (( == ) u) (List.drop (n + 1) own) in
    let own =
      if loops = Apart then List.filter (Fun.negate later) outer.own
      else outer.own
    in
    let outer = { outer with own } and dt = Ops.dtype out in
    let* x = side outer dt in
    let* y =
      one_of [ side outer dt; near outer x; near outer (Ops.load out []) ]
    in
    (* What the form shares, and what the loop before this one stores. *)
    let earlier =
      match own with
      | first :: _ when loops = Apart && n > 0 && Ops.dtype first = dt ->
          [ first ]
      | _ -> []
    in
    let* read =
      match form with
      | Any -> constant (if is_bool dt then [] else earlier)
      | Shared | Nested_sums -> constant common
      | Beside -> map List.singleton (reduction outer dt)
    in
    let* v = map (fun gate -> Ops.where gate x y) (condition outer 1) in
    let v = List.fold_left Ops.add v read in
    let+ gate = option (condition outer 1) in
    let place gate = Ops.index (Ops.nth out 0) [ Shape.valid cell gate ] in
    Ops.store (Option.fold gate ~none:out ~some:place) v
  in
  (* A reduction that each store may read, and other reductions within them. *)
  let* common = common in
  let outer = { outer with own = outer.own @ common } in
  let* stores = all (List.mapi (store common outer) outs) in
  let ended =
    match loops with
    | Together -> Ops.end_ (Ops.group stores) [ i; j ]
    | Nested -> Ops.end_ (Ops.end_ (Ops.group stores) [ j ]) [ i ]
    | Apart ->
        let alone n store =
          let j' = range (4 + n) width in
          let its = Ops.substitute ~calls:Skip ~pass:Once store [ (j, j') ] in
          Ops.end_ its [ j' ]
        in
        Ops.end_ (Ops.group (List.mapi alone stores)) [ i ]
  in
  let sink = named "drawn" [ ended ]
  and vars = [ ("row", at_row); ("trips", trips) ] in
  let+ buffers = filled ~special sink in
  { sink; vars; buffers; computed = written ~vars ~buffers sink }

let kernel =
  bind
    (frequency
       [ (5, constant Any); (1, constant Shared); (1, constant Nested_sums) ])
    kernel_of

(* A product of matrices, each output the sum of a row of one by a column of the
   other, which lies by rows or by columns. The terms may be gated by the count
   of a column, and the sum added to what the output holds. One in three is past
   a size where the lowering changes: of rows 1024 bytes apart, of more outputs
   than registers hold, or of hundreds of terms. With the kernel, what it
   holds. *)
let product =
  let* special = bool and+ is_large = map (( = ) 0) (int_range 0 2) in
  let* rows, width, terms =
    if is_large then
      one_of
        [
          constant (1, 1025, 3);
          of_list [ (5, 64, 9); (17, 16, 5) ];
          constant (1, 3, 515);
        ]
    else
      triple (int_range 1 9)
        (of_list [ 1; 3; 4; 8; 16; 17; 33 ])
        (of_list [ 1; 2; 7; 16; 33; 65 ])
  in
  let length = function
    | Rows -> rows
    | Width -> width
    | Terms -> terms
    | Cells -> rows * width
    | Row_terms -> rows * terms
    | Term_cells -> terms * width
    | Table -> 13
  in
  let range axis n = Ops.range ~axis_type:Weak (Int n) [ axis ] in
  let i = range 0 rows and j = range 1 width and k = range 2 terms in
  let at = { length; places = []; own = []; summed = true; special } in
  let numbers = List.filter (Fun.negate is_bool) types in
  let* dt = of_list numbers in
  (* Floats of 16 bits sum as floats of 32. *)
  let sums = if is_float dt && bytes dt = 2 then Dtype.Float32 else dt in
  let operand size place =
    let few =
      if is_float dt then dt :: [ Dtype.Int8 ] else [ dt; Dtype.Int8 ]
    in
    let+ from = of_list few in
    Ops.cast (read at from size place) sums
  in
  let* by_columns = if width > 1024 then constant false else bool in
  let place =
    if by_columns then Ops.O.((j * int terms) + k)
    else Ops.O.((k * int width) + j)
  in
  let* x = operand Row_terms Ops.O.((i * int terms) + k)
  and+ y = operand Term_cells place in
  let* is_gated = bool and+ is_added = bool in
  let term = Ops.mul x y in
  let term =
    if is_gated then Ops.where Ops.O.(k < j + int 1) term (like term 0)
    else term
  in
  let settled x = if is_float dt then settled x else x in
  let sum = settled (Ops.cast (Ops.reduce term Op.Add [ k ]) dt) in
  let cell = Ops.O.((i * int width) + j) in
  let out = Ops.index (buffer 0 dt (rows * width)) [ cell ] in
  let v = if is_added then settled (Ops.add (Ops.load out []) sum) else sum in
  let sink = named "product" [ Ops.end_ (Ops.store out v) [ i; j ] ] in
  let labels =
    [
      ("has terms 1024 bytes apart", width > 1024);
      ("has more outputs than registers hold", rows * width > 256 && rows > 2);
      ("sums hundreds of terms", terms > 256);
      ("gates its terms by the column", is_gated && terms > 1 && width > 1);
      ("sums along the columns of both", by_columns);
      ("adds to its output", is_added);
      ("sums floats of 16 bits", is_float dt && bytes dt = 2);
      ("sums integers", not (is_float dt));
    ]
  in
  let+ buffers = filled ~special sink in
  ({ sink; vars = []; buffers; computed = written ~buffers sink }, labels)

(* A kernel of one row stores integers in an order that it reads. Half the rows
   are longer than eight vectors by less than one, which leaves a loop of whole
   vectors no trip past the eighth. Half the values are compared with a quotient
   of the count that is constant over many trips. *)
let positions = outputs + (List.length sizes * List.length types)

let scattered =
  let* dt = of_list Dtype.ints in
  let past_eight_vectors =
    let* lanes = of_list [ 4; 8; 16 ] in
    map (fun left -> (8 * lanes) + left) (int_range 1 (lanes - 1))
  in
  let* n = one_of [ int_range 1 200; past_eight_vectors ] in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let length = function Table -> 13 | _ -> n in
  let places = [ (Rows, i) ] in
  let at = { length; places; own = []; summed = false; special = false } in
  let compared =
    let+ d = of_list [ 7; 64; 100 ] and+ negated = bool and+ y = leaf at dt in
    let count = Ops.cast i dt in
    let q = alu Truncdiv count [ like count d ] in
    alu Max (if negated then alu Xor q [ like q (-1) ] else q) [ y ]
  in
  let* v = one_of [ compared; bind (int_range 1 3) (fun d -> value at d dt) ] in
  let place = Ops.load (Ops.index (buffer positions Int64 n) [ i ]) [] in
  let store = Ops.store (Ops.index (buffer 0 dt n) [ place ]) v in
  let sink = named "scattered" [ Ops.end_ store [ i ] ] in
  let+ buffers = filled sink and+ order = permutation (List.init n Fun.id) in
  let order = Array.of_list (List.map (of_int Dtype.Int64) order) in
  let others = List.remove_assoc positions buffers in
  let buffers = (positions, order) :: others in
  { sink; vars = []; buffers; computed = written ~buffers sink }

(* The trips of a loop read what the trips before them stored of a row. The loop
   counts them, or repeats while a count that it stores is below a limit that a
   buffer holds. *)
let counter = 1
let limit = positions + 1

let carried =
  let* special = bool in
  let* trips = int_range 1 5 and+ width = of_list [ 1; 2; 5; 8; 9 ] in
  let* dt = of_list types in
  let t = Ops.range ~axis_type:Loop (Int trips) [ 0 ] in
  let j = Ops.range ~axis_type:Loop (Int width) [ 1 ] in
  let length = function
    | Rows -> trips
    | Width -> width
    | Table -> 13
    | _ -> trips * width
  in
  let element = Ops.index (Ops.after (buffer 0 dt width) [ t ]) [ j ] in
  let cell = Ops.O.((t * Ops.int width) + j) in
  let places = [ (Cells, cell); (Width, j); (Rows, t) ] in
  let own = [ Ops.load element [] ] in
  let at = { length; places; own; summed = false; special } in
  let* v = bind (int_range 1 3) (fun depth -> value at depth dt) in
  let row = Ops.end_ (Ops.store element v) [ j ] in
  let counted = named "carried" [ Ops.end_ row [ t ] ] in
  let repeated =
    let l = Ops.loop 2 in
    let only u = Ops.index u [ Ops.int 0 ] in
    let count = buffer counter Dtype.Int32 1 in
    let trip = Ops.load (only (Ops.after count [ l ])) [] in
    let within u x x' = Ops.substitute ~calls:Skip ~pass:Once u [ (x, x') ] in
    let element' = Ops.index (Ops.after (buffer 0 dt width) [ l ]) [ j ] in
    let row = within (within row element element') t (Ops.cast trip Weak_int) in
    let next = Ops.add trip (like trip 1) in
    let advance = Ops.store (only (Ops.after count [ row ])) next in
    let bound = Ops.load (only (buffer limit Dtype.Int32 1)) [] in
    let cond = Ops.lt next bound in
    named "repeated" [ Ops.backedge advance ~loop:l ~cond ]
  in
  let* repeats = bool in
  let sink = if repeats then repeated else counted in
  let+ buffers = filled ~special sink in
  let held n = [| of_int Dtype.Int32 n |] in
  let set slot n buffers =
    if repeats then (slot, held n) :: List.remove_assoc slot buffers
    else buffers
  in
  let buffers = set counter 0 (set limit trips buffers) in
  let computed () = set counter trips (Interpreter.run ~buffers counted) in
  { sink; vars = []; buffers; computed }

(* A loop calls a function of the host, which adds one to each byte of a row,
   once or twice, and may then store a value of the row and of what it read
   before the call. *)
let calling =
  let* trips = int_range 1 4 and+ width = of_list [ 1; 3; 8; 16; 33 ] in
  let* times = int_range 1 2 and+ stores = int_range 0 2 in
  let t = Ops.range ~axis_type:Loop (Int trips) [ 0 ] in
  let p = Ops.range ~axis_type:Loop (Int width) [ 1 ] in
  let a = buffer 0 Dtype.Uint8 (trips * width) in
  let byte a p = Ops.index a [ Ops.O.((t * Ops.int width) + p) ] in
  let length = function Table -> 13 | _ -> trips in
  let places = [ (Rows, t) ] in
  let at = { length; places; own = []; summed = false; special = false } in
  let* dt = of_list types in
  let* before = list ~size:(int_range 0 3) (bind (of_list types) (leaf at)) in
  let loaded u = if Ops.op u = Op.Index then Ops.load u [] else u in
  let before = List.map loaded before in
  let call a = Called.add_one (byte a (Ops.int 0)) width in
  let first = call (Ops.after a before) in
  let calls =
    if times = 1 then [ first ] else [ call (Ops.after a [ first ]) ]
  in
  let last a = byte a (Ops.int (width - 1)) in
  let read = Ops.load (last (Ops.after a calls)) [] in
  let own = before @ List.map (Ops.cast read) types in
  let* v = value { at with own } 2 dt in
  let o = buffer 1 dt trips in
  let stored o v = Ops.store (Ops.index o [ t ]) v in
  let effects =
    if stores = 0 then calls else [ stored (Ops.after o calls) v ]
  in
  let sink = named "calling" [ Ops.end_ (Ops.group effects) [ t ] ] in
  (* The same, the calls written out. *)
  let more x = Ops.add x (like x times) in
  let v = Ops.substitute ~calls:Skip ~pass:Once v [ (read, more (last a)) ] in
  let row = Ops.end_ (Ops.store (byte a p) (more (byte a p))) [ t; p ] in
  let alone = if stores = 0 then [] else [ Ops.end_ (stored o v) [ t ] ] in
  let+ buffers = filled sink in
  let computed = written ~buffers (Ops.sink (row :: alone)) in
  { sink; vars = []; buffers; computed }

let pp ppf k = Format.pp_print_string ppf (Uir.render ~color:false k.sink)

(* Which element a trip reads: its own, or another trip's. *)
type move = Own | Mirrored | Next | Halved

let moved move n r =
  match move with
  | Own -> r
  | Mirrored -> Ops.O.(int Stdlib.(n - 1) - r)
  | Next -> alu Mod Ops.O.(r + int 1) [ Ops.int n ]
  | Halved -> alu Div r [ Ops.int 2 ]

(* What stores an output: an end each of its elements, one for each trip or all
   in a loop within each, a sum one, and a store in no loop over the range its
   first. *)
type closer = Ends | Fills | Sums | Stores

type read = {
  by : int;
  from : int;
  move : move;
  across : move;  (** The trip of the loop around whose elements it reads. *)
  is_summed : bool;  (** Whether a trip sums every element, in a loop. *)
}

(* Loops over one range, in turn, ends and reductions in every mix, each into an
   output of its own and, if [around], each in a loop over another. *)
type closing = {
  kernel : kernel;
      (** The interpreter computes the loops in turn, with ranges for each. *)
  axis_type : Ops.Axis_type.t;
  around : Ops.Axis_type.t option;
  uneven : bool;
      (** Whether vectors of the range, which threads may share, leave lanes. *)
  closers : closer list;
  reads : read list;  (** What the loops read of what others store. *)
  is_bare : bool;  (** Whether an index stands for each load. *)
}

(* A loop reads what the later ones store as it was before the kernel, which
   nothing in the graph says, what the earlier ones stored after them, which it
   says, and its own output as each of its trips finds it. *)
let closing_one_range =
  let axis = of_list Ops.Axis_type.[ Loop; Weak ] in
  (* One in ten is a weak loop that adds to a row, between a sum of what the row
     held and one of what it holds then. *)
  let* is_between = map (( = ) 0) (int_range 0 9) in
  let* axis_type = if is_between then constant Ops.Axis_type.Weak else axis
  and+ around =
    if is_between then constant None
    else frequency [ (2, constant None); (1, map Option.some axis) ]
  in
  let* n =
    if is_between then constant 33 else of_list [ 1; 3; 4; 7; 8; 9; 16; 33; 40 ]
  and+ dt = of_list (Dtype.ints @ [ Float32; Float64 ]) in
  let outer = if around = None then 1 else 3 in
  let* closers =
    if is_between then constant [ Sums; Ends; Sums ]
    else
      list ~size:(int_range 2 4)
        (frequency
           ([ (6, constant Ends); (3, constant Sums); (1, constant Stores) ]
           (* Two trips of a weak range store no cell. *)
           @ if axis_type = Loop then [ (1, constant Fills) ] else []))
  in
  let count = List.length closers in
  let numbers = List.init count Fun.id in
  let row i = if List.nth closers i = Sums then 1 else n in
  let output i = buffer i dt (outer * row i) in
  let read by =
    let stored = List.filter (fun i -> List.nth closers i <> Sums) numbers in
    let is_filled = List.nth closers by = Fills in
    let others = List.filter (fun i -> not (is_filled && i = by)) stored in
    let* from = of_list (count :: others) in
    (* No trip of a weak range loads elsewhere what another stores. A store in
       no loop may load any trip's. *)
    let move axis_type =
      if from = by || (axis_type = Some Ops.Axis_type.Weak && from <> count)
      then constant Own
      else of_list [ Own; Mirrored; Next; Halved ]
    in
    let is_store = List.nth closers by = Stores in
    let may_sum =
      n < 10 && from <> by
      && List.nth closers by <> Stores
      && (axis_type = Loop || from = count)
    in
    let+ move = move (if is_store then None else Some axis_type)
    and+ across = move around
    and+ is_summed =
      if may_sum then map (( = ) 0) (int_range 0 3) else constant false
    in
    { by; from; move; across; is_summed }
  in
  let reads by = list ~size:(int_range 1 3) (read by) in
  let* reads = all (List.map reads numbers) in
  let reads =
    let each from by =
      { by; from; move = Own; across = Own; is_summed = false }
    in
    if is_between then
      [ [ each 1 0 ]; [ each 1 1; each count 1 ]; [ each 1 2 ] ]
    else reads
  in
  (* A value that is an index is a load of it that lowering adds. *)
  let* order = permutation numbers and+ is_bare = bool in
  let sink ~is_bare range around order =
    let add_loop earlier i =
      let k = match around i with Some k -> k | None -> Ops.int 0 in
      let at r = Ops.O.((k * Ops.int (row i)) + r) in
      let given = buffer count dt (outer * n) in
      let within a = Ops.range (Int n) [ ((2 + a) * count) + i ] in
      let value r =
        let load { from; move; across; is_summed; by = _ } =
          let before = Option.to_list (List.assoc_opt from earlier) in
          let all = if from = count then given else output from in
          let load all p =
            let place = Ops.O.((moved across outer k * Ops.int n) + p) in
            let at = Ops.index all [ place ] in
            if is_bare then at else Ops.load at []
          in
          let all = Ops.after all before and each = within 0 in
          if is_summed then
            let term = Ops.add (load all each) (load given r) in
            Ops.reduce term Op.Add [ each ]
          else load all (moved move n r)
        in
        let loads = List.map load (List.nth reads i) in
        List.fold_left Ops.add (List.hd loads) (List.tl loads)
      in
      let store r v = Ops.store (Ops.index (output i) [ at r ]) v in
      let r = range i in
      let loop =
        match List.nth closers i with
        | Ends -> Ops.end_ (store r (value r)) [ r ]
        | Fills ->
            let each = within 1 in
            Ops.end_ (Ops.end_ (store each (value r)) [ each ]) [ r ]
        | Sums -> store (Ops.int 0) (Ops.reduce (value r) Op.Add [ r ])
        | Stores -> store (Ops.int 0) (value (Ops.int 0))
      in
      let ks = Option.to_list (around i) in
      (i, if ks = [] then loop else Ops.end_ loop ks) :: earlier
    in
    let loops = List.fold_left add_loop [] numbers in
    named "closing" (List.map (fun i -> List.assoc i loops) order)
  in
  let range i = Ops.range ~axis_type (Int n) [ i ] in
  let ranges_around i =
    let range axis_type = Ops.range ~axis_type (Int outer) [ count + i ] in
    Option.map range around
  in
  let one = sink ~is_bare (fun _ -> range 0) (fun _ -> ranges_around 0) order in
  let+ buffers = filled one in
  let computed () =
    Interpreter.run ~buffers (sink ~is_bare:false range ranges_around numbers)
  in
  {
    kernel = { sink = one; vars = []; buffers; computed };
    axis_type;
    around;
    uneven = axis_type = Weak && n > 4 && n mod 4 <> 0;
    closers;
    reads =
      List.filter
        (fun r -> r.from <> r.by && r.from <> count)
        (List.concat reads);
    is_bare;
  }

let contents =
  Testable.contramap (List.map Run.stored) (Testable.list Dtypes.value)

let leaves r k want =
  let prg = Codegen.compile (Codegen.linearize k.sink r) r in
  let vars = ("entry", Called.added ()) :: k.vars in
  List.iter
    (fun (slot, got) ->
      let want = Array.to_list (List.assoc slot want) in
      equal
        ~msg:(Printf.sprintf "slot %d" slot)
        contents want (Array.to_list got))
    (Run.on_host ~vars prg k.buffers)

let writes_what_it_computes r k = leaves r k (k.computed ())

let as_listed k = writes_what_it_computes (Run.instructions ()) k

(* The constant that [u] is, committed to a type or not. *)
let rec constant u =
  match (Ops.op u, Ops.arg u) with
  | Op.Const, Const c -> Some c
  | Cast, _ when Dtype.mem (Ops.dtype (Ops.nth u 0)) Dtype.weaks ->
      constant (Ops.nth u 0)
  | _ -> None

(* What the kernels drawn must hold, each often enough that every run meets
   it. *)
let holds_each ~cover k =
  let nodes = Ops.toposort ~calls:Skip k.sink in
  let some f = List.exists f nodes in
  let from u = Ops.nth u 0 in
  let converts f = some (fun u -> Ops.op u = Op.Cast && f u) in
  let is_int dt = Dtype.is_int dt && not (is_bool dt) in
  let reads f = some (fun u -> Ops.op u = Op.Index && f (Ops.dtype u)) in
  let computes ops f =
    some (fun u -> List.mem (Ops.op u) ops && f (Ops.dtype (from u)))
  in
  let by_value ops =
    some (fun u ->
        List.mem (Ops.op u) ops
        && is_int (Ops.dtype u)
        && Ops.dtype u <> Weak_int
        && constant (Ops.nth u 1) = None)
  in
  let holds_special (_, a) =
    Array.exists (function `Float x -> not (Float.is_finite x) | _ -> false) a
  in
  let reduces f = some (fun u -> Ops.op u = Op.Reduce && f (Ops.src u)) in
  let holds u x = Ops.reaches ~calls:Skip u x in
  let slot u = (Ops.param_arg_of (Ops.buf_uop u)).slot in
  let names name = some (fun u -> Interpreter.name u = Some name) in
  let reads_size size =
    let first = outputs + (index_of size sizes * List.length types) in
    some (fun u ->
        Ops.op u = Op.Index
        && slot u >= first
        && slot u < first + List.length types)
  in
  let reads_at f =
    some (fun u -> Ops.op u = Op.Index && slot u >= outputs && f (Ops.nth u 1))
  in
  let stores = List.filter (Ops.is Op.Store) nodes in
  (* The loops of one store each: what each stores and those after it. *)
  let turns =
    let alone u = Ops.is Op.End u && Ops.is Op.Store (from u) in
    let rec turns = function
      | [] -> []
      | u :: later -> (slot (from (from u)), later) :: turns later
    in
    turns (List.filter alone nodes)
  in
  let reads_slot s u =
    List.exists
      (fun x -> Ops.is Op.Load x && slot (from x) = s)
      (Ops.toposort ~calls:Skip u)
  in
  let long u =
    Ops.op u = Op.Range && constant (from u) = Some (`Int (Bigint.of_int 515))
  in
  List.iter
    (fun (label, holds) -> cover label holds)
    [
      ("reads floats of 16 bits", reads (fun dt -> is_float dt && bytes dt = 2));
      ("reads truth values", reads is_bool);
      ( "reads elements out of their order",
        some (fun u ->
            Ops.op u = Op.Index
            && List.exists
                 (fun p -> List.mem (Ops.op p) Op.[ Div; Mod ])
                 (Ops.toposort ~calls:Skip (Ops.nth u 1))) );
      ( "reads elements in reverse",
        reads_at (fun p ->
            List.exists
              (fun u ->
                Ops.op u = Op.Mul
                && List.exists
                     (fun x -> constant x = Some (`Int Bigint.minus_one))
                     (Ops.src u))
              (Ops.toposort ~calls:Skip p)) );
      ("reads a place where a gate holds", reads_at (Ops.is Op.Where));
      ("reads a NaN or an infinity", List.exists holds_special k.buffers);
      ( "converts an infinity or a NaN to an integer",
        converts (fun u ->
            is_int (Ops.dtype u)
            &&
            match constant (from u) with
            | Some (`Float x) -> not (Float.is_finite x)
            | _ -> false) );
      ( "converts a constant to a float",
        converts (fun u ->
            is_float (Ops.dtype u)
            && constant (from u) <> None
            && not (Dtype.mem (Ops.dtype (from u)) Dtype.weaks)) );
      ( "converts a float to an integer",
        converts (fun u ->
            is_int (Ops.dtype u)
            && is_float (Ops.dtype (from u))
            && constant (from u) = None) );
      ( "converts a float to another",
        converts (fun u ->
            is_float (Ops.dtype u)
            && is_float (Ops.dtype (from u))
            && constant (from u) = None) );
      ("takes a float's bits", computes [ Bitcast ] is_float);
      ( "takes a float of bits",
        some (fun u -> Ops.op u = Op.Bitcast && is_float (Ops.dtype u)) );
      ("combines truth values", computes [ And; Or; Xor; Cmpeq ] is_bool);
      ("divides by a value", by_value [ Truncdiv; Truncmod; Div; Mod ]);
      ("shifts by a value", by_value [ Shl; Shr ]);
      ("divides floats", computes [ Fdiv ] is_float);
      ("takes a square root", computes [ Sqrt ] is_float);
      ("multiplies and adds", computes [ Mulacc ] is_float);
      ("takes a maximum of floats", computes [ Max ] is_float);
      ("reduces along two loops", reduces (fun src -> List.length src = 3));
      ( "reduces as many terms as a row holds",
        reduces (fun src ->
            List.exists (fun r -> constant (Ops.nth r 0) = None) (List.tl src))
      );
      ( "ends a loop within a loop",
        some (fun u ->
            Ops.op u = Op.End
            && List.exists
                 (fun v -> Ops.op v = Op.End)
                 (Ops.toposort ~calls:Skip (from u))) );
      ("reads a place that a run names", names "row");
      ("counts to what a run names", names "trips");
      ( "reads what a loop before it stores, as it was",
        List.exists (fun (s, later) -> List.exists (reads_slot s) later) turns
      );
      ("looks an element up in a table", reads_size Table);
      ("multiplies a matrix's column", reads_size Term_cells);
      ( "compares two counts",
        some (fun u ->
            Ops.op u = Op.Cmplt
            && List.for_all
                 (fun x -> Ops.dtype x = Weak_int && constant x = None)
                 (Ops.src u)) );
      ( "reduces a reduction",
        reduces (fun src ->
            List.exists (Ops.is Op.Reduce)
              (Ops.toposort ~calls:Skip (List.hd src))) );
      ( "stores one reduction twice",
        List.exists
          (fun u ->
            Ops.is Op.Reduce u && List.for_all (Fun.flip holds u) stores)
          nodes
        && List.length stores > 1 );
      ("has a long row or many terms", some long);
      ( "reads the greatest integer of a type",
        some (fun u ->
            Ops.is Op.Param u
            && is_int (Ops.dtype u)
            &&
            let most = `Int (snd (Dtypes.int_bounds (Ops.dtype u))) in
            let held = List.assoc_opt (Ops.param_arg_of u).slot k.buffers in
            Option.fold held ~none:false ~some:(Array.mem most)) );
    ]

let drawn ~cover holds k =
  holds_each ~cover k;
  holds k

let of_matrices ~cover holds (k, labels) =
  List.iter (fun (label, holds) -> cover label holds) labels;
  holds k

(* Loops of effects in order. *)

let from_earlier_trips ~cover holds k =
  let nodes = Ops.toposort ~calls:Skip k.sink in
  let read u =
    Ops.op u = Op.Load && Ops.op (Ops.nth (Ops.nth u 0) 0) = Op.After
  in
  let repeats u =
    Ops.is Op.Range u
    && Ops.axis_id u = [ 0 ]
    && Dtype.Value.(Ops.vmax u > of_int 0)
  in
  cover "reads what a trip before stored"
    (List.exists read nodes && List.exists repeats nodes);
  cover "repeats while a condition holds"
    (List.exists (Ops.is Op.Backedge) nodes
    && List.assoc limit k.buffers <> [| `Int Bigint.one |]);
  holds k

let by_calls ~cover holds k =
  let stores =
    List.exists (Ops.is Op.Store) (Ops.toposort ~calls:Skip k.sink)
  in
  cover "a loop whose only effect is a call" (not stores);
  cover "a loop that calls and stores" stores;
  holds k

(* An output that the kernel reads and stores, and what a loop leaves in a
   register, keep their order while chains run beside each other. *)
let beside_each_other k =
  let r = Run.instructions () in
  let few = Checked.holding_few r in
  let codes r =
    List.map Isa.code (Ops.src (Ops.nth (Codegen.linearize k.sink r) 1))
  in
  cover "chains beside each other" (codes r <> codes few);
  writes_what_it_computes few k

let is_later r = r.from > r.by

(* Whether loops over a weak range may be joined where they have no place, since
   what a load finds before a later store is an order that joining does not see:
   the loops around one that runs between them, or the first and the last of two
   orders with the last and the first. *)
let may_join_in_a_circle c =
  let order r = if is_later r then (r.by, r.from) else (r.from, r.by) in
  let clash r r' =
    let u, v = order r and u', v' = order r' in
    let is_apart = List.for_all (fun x -> x <> u' && x <> v') [ u; v ] in
    (is_later r || is_later r') && (v = u' || is_apart)
  in
  (c.axis_type = Weak || c.around = Some Weak)
  && List.exists (fun r -> List.exists (clash r) c.reads) c.reads

(* What lowering says of a loop that comes after itself. *)
let runs_in_a_circle =
  "graph_rewrite does not terminate: a node's rewrite depends on itself"

(* Whether one of two loops over an ordered range, neither after the other,
   loads what the other, or what that comes after, stores later. *)
let is_unordered c =
  let numbers = List.init (List.length c.closers) Fun.id in
  let rec before i =
    let reads = List.filter (fun r -> r.by = i && not (is_later r)) c.reads in
    i :: List.concat_map (fun r -> before r.from) reads
  in
  let is_ordered i =
    c.around = Some Loop
    || (c.axis_type = Loop && List.nth c.closers i <> Stores)
  in
  let clash u v =
    let loads r = r.by = u && List.mem r.from (before v) in
    let is_apart = not (List.mem u (before v) || List.mem v (before u)) in
    is_apart && List.exists (fun r -> is_later r && loads r) c.reads
  in
  let ordered = List.filter is_ordered numbers in
  List.exists (fun u -> List.exists (clash u) ordered) ordered

let with_a_range_each c =
  let by closer r = List.nth c.closers r.by = closer in
  let later label is_read =
    cover label (List.exists (fun r -> is_later r && is_read r) c.reads)
  in
  let is_in_turn closer r = by closer r && not (is_later r) in
  later "an end reads another trip's element, which is stored later" (fun r ->
      by Ends r && r.move <> Own);
  later "a reduction reads another trip's element, which is stored later"
    (fun r -> by Sums r && r.move <> Own);
  later "an ordered loop reads its trip's element, which is stored later"
    (fun r -> r.move = Own && c.axis_type = Loop);
  later "a weak loop reads its trip's element, which is stored later" (fun r ->
      r.move = Own && c.axis_type = Weak);
  later "a loop reads an element that two trips do, which is stored later"
    (fun r -> r.move = Halved);
  later "a loop reads what a store in no loop stores later" (fun r ->
      (not (by Stores r)) && List.nth c.closers r.from = Stores);
  later "ordered loops in a weak one read what is stored later" (fun _ ->
      c.around = Some Weak && c.axis_type = Loop);
  later "weak loops in an ordered one read what is stored later" (fun _ ->
      c.around = Some Loop && c.axis_type = Weak);
  later "a loop in another reads what another trip of that stores later"
    (fun r -> c.around <> None && r.across <> Own);
  cover "an end reads what another stored, whose vectors leave lanes"
    (c.uneven && List.exists (is_in_turn Ends) c.reads);
  cover "a reduction reads what an end stored"
    (List.exists (is_in_turn Sums) c.reads);
  let is_next r r' = r'.by = r.from && is_later r' in
  later "a loop waits for one that waits for another" (fun r ->
      List.exists (is_next r) c.reads);
  cover "loops that read nothing of each other" (c.reads = []);
  let want = c.kernel.computed () in
  let is_refused = Option.is_some (Own_ranges.unordered c.kernel.sink) in
  if is_refused then
    equal ~msg:"two loops in no order" Testable.bool true (is_unordered c);
  let r = Run.instructions () in
  let fails =
    match leaves r c.kernel want with
    | () -> false
    | exception Invalid_argument _ when is_refused -> true
    | exception Invalid_argument m
      when m = runs_in_a_circle && may_join_in_a_circle c ->
        true
  in
  cover "ordered loops that are refused" is_refused;
  cover "ordered loops of indices that are refused" (is_refused && c.is_bare);
  (* Where a target has no vectors, loops hardly ever join in a circle. *)
  if Option.is_some r.registers then
    cover "weak loops that are joined in a circle, which do not compile"
      (fails && not is_refused);
  cover "loops that compile where one reads what is stored later"
    (List.exists is_later c.reads && not fails);
  cover "a loop within one reads what is stored later"
    (List.exists (fun r -> is_later r && r.is_summed) c.reads);
  cover "a loop within one stores what is read before"
    (List.exists
       (fun r -> is_later r && List.nth c.closers r.from = Fills)
       c.reads)

let gpu = Nvidia.renderer (Kernel_calls.target_of_string "CUDA:NVIDIA:sm_89")

(* A float's sum in blocks, the last one padded, as a GPU runs it. *)
let in_blocks k =
  let nested = Chains.nest gpu k.sink in
  let reduces u =
    match (Ops.op u, Ops.arg u) with
    | Op.Reduce, Reduce { op; _ } -> Some (op, is_float (Ops.dtype u))
    | _ -> None
  in
  let reduced = List.filter_map reduces (Ops.toposort ~calls:Skip k.sink) in
  let has_sum = List.mem (Op.Add, true) reduced in
  equal ~msg:"runs in blocks" Testable.bool has_sum (nested != k.sink);
  let beside label f =
    cover (label ^ " beside a float's sum") (has_sum && List.exists f reduced)
  in
  beside "a maximum" (fun (op, _) -> op = Op.Max);
  beside "a product" (fun (op, _) -> op = Op.Mul);
  beside "an integer's sum" (fun (op, of_floats) ->
      op = Op.Add && not of_floats);
  let vars = k.vars and buffers = k.buffers in
  let got = written ~vars ~buffers nested () in
  List.iter
    (fun (slot, want) ->
      equal
        ~msg:(Printf.sprintf "slot %d" slot)
        contents (Array.to_list want)
        (Array.to_list (List.assoc slot got)))
    (k.computed ())

(* The laws of the kernels drawn, each of which [holds]. [cover] counts what
   they hold: a run of few kernels need not meet everything. *)
let laws ~cover ~count holds =
  let law name ?(share = 1) pp kernels holds =
    prop name ~count:(count / share) (with_pp pp kernels) holds
  in
  [
    law "a kernel writes what the interpreter computes" pp kernel
      (drawn ~cover holds);
    law "a product of matrices writes what the interpreter computes" ~share:2
      (fun ppf (k, _) -> pp ppf k)
      product (of_matrices ~cover holds);
    law
      "a kernel that stores in an order it reads writes what the interpreter \
       computes"
      pp scattered holds;
    law
      "a loop that reads what its earlier trips stored writes what the \
       interpreter computes"
      ~share:2 pp carried
      (from_earlier_trips ~cover holds);
    law
      "a loop that calls a function writes what the interpreter computes with \
       the function's effects"
      ~share:2 pp calling (by_calls ~cover holds);
  ]

let () =
  exit
    (run "drawn kernels"
       [
         group "as the host's instructions are listed"
           (laws ~cover:(cover ?share:None) ~count:300 as_listed);
         prop
           "loops over one range write what the interpreter computes with a \
            range for each, or do not compile"
           ~count:300
           (with_pp (fun ppf c -> pp ppf c.kernel) closing_one_range)
           with_a_range_each;
         prop "a float's sum in blocks leaves what else its loop computes"
           ~count:100
           (with_pp pp (kernel_of Beside))
           in_blocks;
         group "listed for a processor that holds few"
           (laws ~cover:(fun _ _ -> ()) ~count:50 beside_each_other);
       ])
