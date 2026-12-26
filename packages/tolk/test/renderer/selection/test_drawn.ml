(* Drawn kernels, compiled to the host's instructions and run on it: each writes
   what the interpreter computes node by node, and its registers are allocated
   as Allocation checks. *)

open Windtrap
open Tolk
open Gen

(* A kernel of rows stores values that a small grammar draws over what its
   buffers hold, its own outputs included. Floats hold small integers, whose
   sums no order rounds. *)

let of_int dt n = Dtype.truncate dt (`Int (Bigint.of_int n))
let like x n = Shape.const_like x (of_int (Ops.dtype x) n :> Dtype.const)
let alu op x ys = Ops.alu x op ys
let floats = Dtype.[ Float32; Float64 ]
let types = Dtype.ints @ floats
let buffer slot dt n = Shape.param ~shape:[ Int n ] slot dt
let outputs = 2

(* Slots are numbered by what they hold: the outputs, then for each size a
   buffer of each type. *)
type size = Rows | Width | Terms | Cells | Row_terms | Table

let sizes = [ Rows; Width; Terms; Cells; Row_terms; Table ]

let rec all = function
  | [] -> constant []
  | g :: gs -> map (fun (x, xs) -> x :: xs) (pair g (all gs))

let index_of x xs = Option.get (List.find_index (fun y -> y = x) xs)

(* Where a value is computed: the elements it may read, each a size and a place,
   which count the trips of the loops around it, and [own], what the kernel's
   outputs hold where it stores. *)
type at = {
  length : size -> int;
  places : (size * Ops.t) list;
  own : Ops.t list;
}

let read at dt size place =
  let k = (index_of size sizes * List.length types) + index_of dt types in
  Ops.index (buffer (outputs + k) dt (at.length size)) [ place ]

let near x =
  let+ n = of_list [ 0; 1; -1; 2; 3; 7; 100; 127; 255 ] in
  like x n

(* What a loaded place selects of a table, and 0 past its end. *)
let looked_up at dt (size, place) =
  let k = read at Dtype.Int32 size place in
  let bits = Ops.bitcast k Uint32 in
  let inside = Ops.lt bits (like bits (at.length Table)) in
  read at dt Table (Shape.valid k inside)

let leaf at dt =
  let place = of_list at.places in
  let own = List.filter (fun u -> Ops.dtype u = dt) at.own in
  frequency
    ([
       (6, map (fun (size, place) -> read at dt size place) place);
       (1, map (fun (_, place) -> Ops.cast place dt) place);
       (1, map (looked_up at dt) place);
     ]
    @ if own = [] then [] else [ (4, of_list own) ])

let rec value at depth dt =
  if depth = 0 then leaf at dt
  else
    let operand = value at (depth - 1) dt in
    let binary op = map (fun (x, y) -> alu op x [ y ]) (pair operand operand) in
    let by op ns =
      let+ x = operand and+ n = of_list ns in
      alu op x [ like x n ]
    in
    let cast =
      let* from =
        of_list (if List.mem dt floats then [ Dtype.Int8 ] else types)
      in
      (* A float converts to an integer where that holds it. *)
      let from = if List.mem from floats then Dtype.Int32 else from in
      let depth = if List.mem dt floats then 0 else depth - 1 in
      map (fun x -> Ops.cast x dt) (value at depth from)
    in
    let any =
      [
        (2, leaf at dt);
        (3, binary Add);
        (2, binary Sub);
        (2, binary Max);
        (4, selection at depth dt);
        (2, cast);
      ]
    in
    let last = Dtype.bitsize dt - 1 in
    let whole =
      [
        (2, binary Mul);
        (2, by Xor [ -1; 3 ]);
        (1, by And [ 7; 127 ]);
        (2, by Shl [ 0; 1; 3; last ]);
        (2, by Shr [ 0; 1; 3; last ]);
        (2, by Truncdiv [ 1; 2; 3; 7; 10; 16; 100 ]);
        (1, by Truncmod [ 3; 8 ]);
      ]
    in
    frequency (if List.mem dt floats then any else any @ whole)

and selection at depth dt =
  let* x = value at (depth - 1) dt in
  let+ gate = condition at (depth - 1)
  and+ y = one_of [ value at (depth - 1) dt; near x ]
  and+ swapped = bool in
  if swapped then Ops.where gate y x else Ops.where gate x y

(* A comparison: of a count, which lanes know, of a row's element, which each
   trip of a row finds again, or of any value. *)
and condition at depth =
  let compared x =
    let+ op = of_list Op.[ Cmplt; Cmpne; Cmpeq ] and+ n = int_range 0 4 in
    alu op x [ like x n ]
  in
  let count = bind (of_list at.places) (fun (_, place) -> compared place) in
  let flag = compared (read at Dtype.Uint8 Rows (List.assoc Rows at.places)) in
  let other =
    bind (of_list types) (fun dt -> bind (value at depth dt) compared)
  in
  frequency [ (2, count); (4, flag); (2, other) ]

type kernel = { sink : Ops.t; buffers : (int * Dtype.value array) list }

(* Small integers in each buffer of [sink]. *)
let filled sink =
  let params = List.filter (Ops.is Op.Param) (Ops.toposort ~calls:Skip sink) in
  let elements u =
    let dt = Ops.dtype u in
    let low, high = if Dtype.is_unsigned dt then (0, 18) else (-6, 18) in
    let elements =
      array ~size:(Gen.constant (Shape.max_numel u)) (int_range low high)
    in
    map (fun a -> ((Ops.param_arg_of u).slot, Array.map (of_int dt) a)) elements
  in
  all (List.map elements params)

let kernel =
  let* rows = int_range 1 4 in
  let* width = of_list [ 1; 2; 3; 5; 7; 8; 9; 16; 17; 33 ] in
  let* terms = of_list [ 2; 3; 4; 9; 16; 33; 40 ] in
  let length = function
    | Rows -> rows
    | Width -> width
    | Terms -> terms
    | Cells -> rows * width
    | Row_terms -> rows * terms
    | Table -> 13
  in
  let range axis n = Ops.range ~axis_type:Weak (Int n) [ axis ] in
  let i = range 0 rows and j = range 1 width and k = range 2 terms in
  let row_of n place = Ops.O.((i * Ops.int n) + place) in
  let cell = row_of width j in
  let* types = list ~size:(int_range 1 outputs) (of_list types) in
  let out slot dt = Ops.index (buffer slot dt (rows * width)) [ cell ] in
  let outs = List.mapi out types in
  let own = List.map (fun o -> Ops.load o []) outs in
  let outer =
    { length; places = [ (Cells, cell); (Width, j); (Rows, i) ]; own }
  in
  let inner =
    {
      outer with
      places =
        [ (Row_terms, row_of terms k); (Terms, k); (Cells, cell); (Rows, i) ];
    }
  in
  let reduction dt =
    let* depth = int_range 0 2 in
    let+ term = value inner depth dt
    and+ op =
      of_list
        Op.(if List.mem dt floats then [ Add; Max ] else [ Add; Mul; Max ])
    in
    Ops.reduce term op [ k ]
  in
  let side dt =
    let whole = bind (int_range 1 4) (fun depth -> value outer depth dt) in
    let reduced =
      let+ x = reduction dt and+ y = value outer 1 dt in
      Ops.add x y
    in
    frequency [ (3, whole); (2, reduced) ]
  in
  let store out =
    let dt = Ops.dtype out in
    let* x = side dt in
    let* y = one_of [ side dt; near x; near (Ops.load out []) ] in
    let* v = map (fun gate -> Ops.where gate x y) (condition outer 1) in
    let+ gate = option (condition outer 1) in
    let place gate = Ops.index (Ops.nth out 0) [ Shape.valid cell gate ] in
    Ops.store (Option.fold gate ~none:out ~some:place) v
  in
  let* stores = all (List.map store outs) in
  let sink =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"drawn" ())
      [ Ops.end_ (Ops.group stores) [ i; j ] ]
  in
  let+ buffers = filled sink in
  { sink; buffers }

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
  let at = { length; places = [ (Rows, i) ]; own = [] } in
  let compared =
    let+ d = of_list [ 7; 64; 100 ] and+ negated = bool and+ y = leaf at dt in
    let count = Ops.cast i dt in
    let q = alu Truncdiv count [ like count d ] in
    alu Max (if negated then alu Xor q [ like q (-1) ] else q) [ y ]
  in
  let* v = one_of [ compared; bind (int_range 1 3) (fun d -> value at d dt) ] in
  let place = Ops.load (Ops.index (buffer positions Int64 n) [ i ]) [] in
  let store = Ops.store (Ops.index (buffer 0 dt n) [ place ]) v in
  let sink =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"scattered" ())
      [ Ops.end_ store [ i ] ]
  in
  let+ buffers = filled sink and+ order = permutation (List.init n Fun.id) in
  let order = Array.of_list (List.map (of_int Dtype.Int64) order) in
  let others = List.remove_assoc positions buffers in
  { sink; buffers = (positions, order) :: others }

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
  apart : Ops.t;  (** The loops in turn, with ranges for each. *)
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
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"closing" ())
      (List.map (fun i -> List.assoc i loops) order)
  in
  let range i = Ops.range ~axis_type (Int n) [ i ] in
  let ranges_around i =
    let range axis_type = Ops.range ~axis_type (Int outer) [ count + i ] in
    Option.map range around
  in
  let one = sink ~is_bare (fun _ -> range 0) (fun _ -> ranges_around 0) order in
  let+ buffers = filled one in
  {
    kernel = { sink = one; buffers };
    apart = sink ~is_bare:false range ranges_around numbers;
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

let leaves r { sink; buffers } after =
  let out =
    Run.on_host (Codegen.compile (Codegen.linearize sink r) r) buffers
  in
  List.iter
    (fun (slot, got) ->
      let want = Array.to_list (List.assoc slot after) in
      equal
        ~msg:(Printf.sprintf "slot %d" slot)
        contents want (Array.to_list got))
    out

let writes_what_it_computes r k =
  let after = List.map (fun (slot, a) -> (slot, Array.copy a)) k.buffers in
  let write (slot, i, v) = (List.assoc slot after).(i) <- v in
  List.iter write (Interpreter.writes ~buffers:k.buffers k.sink);
  leaves r k after

let as_listed k = writes_what_it_computes (Run.instructions ()) k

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
  let want = Interpreter.run ~buffers:c.kernel.buffers c.apart in
  let is_refused = Option.is_some (Own_ranges.unordered c.kernel.sink) in
  if is_refused then
    equal ~msg:"two loops in no order" Testable.bool true (is_unordered c);
  let fails =
    match leaves (Run.instructions ()) c.kernel want with
    | () -> false
    | exception Invalid_argument _ when is_refused -> true
    | exception Invalid_argument m
      when m = runs_in_a_circle && may_join_in_a_circle c ->
        true
  in
  cover "ordered loops that are refused" is_refused;
  cover "ordered loops of indices that are refused" (is_refused && c.is_bare);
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

let laws ~count holds =
  [
    prop "a kernel writes what the interpreter computes" ~count
      (with_pp pp kernel) holds;
    prop
      "a kernel that stores in an order it reads writes what the interpreter \
       computes"
      ~count (with_pp pp scattered) holds;
  ]

let () =
  exit
    (run "drawn kernels"
       [
         group "as the host's instructions are listed"
           (laws ~count:300 as_listed);
         prop
           "loops over one range write what the interpreter computes with a \
            range for each, or do not compile"
           ~count:200
           (with_pp (fun ppf c -> pp ppf c.kernel) closing_one_range)
           with_a_range_each;
         group "listed for a processor that holds few"
           (laws ~count:100 beside_each_other);
       ])
