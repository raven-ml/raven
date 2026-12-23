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

let contents =
  Testable.contramap (List.map Run.stored) (Testable.list Dtypes.value)

let writes_what_it_computes r { sink; buffers } =
  let after = List.map (fun (slot, a) -> (slot, Array.copy a)) buffers in
  let write (slot, i, v) = (List.assoc slot after).(i) <- v in
  List.iter write (Interpreter.writes ~buffers sink);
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
         group "listed for a processor that holds few"
           (laws ~count:100 beside_each_other);
       ])
