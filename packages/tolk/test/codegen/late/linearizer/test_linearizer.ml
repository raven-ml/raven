open Windtrap
open Tolk

let rejects f = raises_match (Exn.invalid_arg ?sub:None) f

(* The passes, as the codegen pipeline applies them. *)
let split u =
  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
    (After_sources Linearizer.pm_split_ends)

(* Hardware ranges become indices once the ends are split, before the loops are
   chained. *)
let to_special u =
  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
    (After_sources Gpudims.pm_range_to_special)

(* A linearization is written as the sources of a [LINEAR], a program in
   execution order. *)
let linear sink = Ops.v Op.Linear ~src:(Linearizer.linearize sink)

(* [f ()], with ties in topological order, as tinygrad lists them. *)
let toposorted f = Setting.context [ B (Setting.tuple_order, false) ] f

(* The cases of an input golden are its sink's sources, in order. *)
let case file cell =
  List.nth (Ops.src (Golden.sink file)) (int_of_string (cell "src"))

(* Kernels recorded by gen/codegen/late/linearizer.py, with the passes their
   goldens record besides linearization: [`Split] for pm_split_ends, [`Chain]
   for add_control_flow. The CPU kernels are compiled for Clang; [sum_group] and
   [matmul_local] for CUDA, with workgroup memory and barriers;
   [dependent_loop_bound] for no target in particular. [late_bias_load] and the
   three after it pin an order: a bias loaded after the reduction's loop ends, a
   load and its index between two ranges, a load hoisted before the range,
   register stores inside the loop; [sibling_loops_shared_value], a value two
   loops in a loop read, placed before both. The loops are do-while kernels. *)
let kernels =
  [
    ("matmul", [ `Split; `Chain ]);
    ("matmul_noopt", [ `Split; `Chain ]);
    ("softmax", [ `Split; `Chain ]);
    ("conv", [ `Split; `Chain ]);
    ("two_sums", [ `Split; `Chain ]);
    ("transpose", [ `Split; `Chain ]);
    ("variable", []);
    ("dependent_loop_bound", [ `Chain ]);
    ("sum_group", [ `Split; `Chain ]);
    ("matmul_local", [ `Split ]);
    ("late_bias_load", []);
    ("two_nested_range_alt_indexing", []);
    ("range_outer_op_before_phi", []);
    ("simple_unroll", []);
    ("sibling_loops_shared_value", [ `Chain ]);
    ("wait_loop", []);
    ("nested_loop", [ `Chain ]);
    ("two_loops", [ `Chain ]);
    ("loop_in_loop", [ `Chain ]);
  ]

let golden name suffix = name ^ suffix ^ ".golden"
let sink name suffix = Golden.sink (golden name suffix)

(* [recorded pass] is the kernels whose goldens record [pass]. *)
let recorded pass =
  List.filter_map
    (fun (name, passes) -> if List.mem pass passes then Some name else None)
    kernels

let linearized name =
  Golden.graph (golden name "_linear") (fun () ->
      toposorted (fun () -> linear (sink name "")))

let split_kernel name =
  Golden.graph (golden name "_split") (fun () -> split (sink name "_unsplit"))

let chained_kernel name =
  Golden.graph (golden name "_chained") (fun () ->
      Linearizer.add_control_flow (sink name "_unchained"))

(* Laws *)

let positions order =
  let at = Ops.Tbl.create 64 in
  List.iteri (fun i u -> Ops.Tbl.replace at u i) order;
  Ops.Tbl.find at

let is_end u = match Ops.op u with Op.End | Op.Backedge -> true | _ -> false

let is_topological sink order =
  let at = positions order in
  equal (slist Uops.uop Ops.compare) (Ops.toposort ~calls:Skip sink) order;
  equal Uops.uop sink (List.hd (List.rev order));
  List.iter
    (fun u ->
      List.iter
        (fun s ->
          less ~msg:"a source is placed after its user" int ~than:(at u) (at s))
        (Ops.src_without_body u))
    order

(* Each loop end closes the innermost range still open. *)
let loops_nest order =
  let close opened u =
    match (Ops.op u, opened) with
    | Op.Range, _ -> u :: opened
    | (Op.End | Op.Backedge), innermost :: outer ->
        equal ~msg:"a loop end closes the innermost open range" Uops.uop
          innermost (Ops.nth u 1);
        outer
    | (Op.End | Op.Backedge), [] -> fail "a loop end closes no open range"
    | _ -> opened
  in
  ignore (List.fold_left close [] order)

(* A node that runs inside a range comes after the range opens and before the
   end that closes it. *)
let bodies_inside_loops order =
  let at = positions order in
  let ends = Ops.Tbl.create 16 in
  List.iter
    (fun u -> if is_end u then Ops.Tbl.replace ends (Ops.nth u 1) u)
    order;
  List.iter
    (fun u ->
      List.iter
        (fun r ->
          match Ops.Tbl.find_opt ends r with
          | Some e when not (Ops.equal r u) ->
              less ~msg:"a body node is placed before its range" int
                ~than:(at u) (at r);
              less ~msg:"a body node is placed after its loop end" int
                ~than:(at e) (at u)
          | _ -> ())
        (Ops.Nodes.to_list (Ops.ranges u)))
    order

(* A node that runs outside a range comes before the range opens or after the
   end that closes it. *)
let others_outside_loops order =
  let at = positions order in
  List.iter
    (fun e ->
      if is_end e then
        let r = Ops.nth e 1 in
        List.iter
          (fun u ->
            let runs_inside = Ops.Nodes.mem r (Ops.ranges u) in
            if not (runs_inside || Ops.equal u e) then
              satisfies ~claim:"outside the loop" (pair int int)
                (fun (start, stop) -> at u < start || at u > stop)
                (at r, at e))
          order)
    order

(* Each end closes one range after pm_split_ends. *)
let ends_are_single sink =
  List.iter
    (fun u ->
      if Ops.op u = Op.End then
        equal ~msg:"an end closes one range" int 2 (List.length (Ops.src u)))
    (Ops.toposort ~calls:Enter sink)

(* Generated kernels: trees of loops storing into parameters. A loop either
   closes its own range, or [fuses] its children's ends into its own, as kernels
   ending several ranges at once do. Its size is a constant or a variable from
   [0] to a bound, as a symbolic shape is. A store may read the output of the
   effect before it, so that sibling loops depend on each other. *)
type size = Fixed of int | Up_to of int

type item =
  | Store of { reads : bool }
  | Loop of { size : size; fuses : bool; body : item list }

let rec item depth =
  let open Gen in
  let store = map (fun reads -> Store { reads }) bool in
  if depth = 0 then store
  else
    frequency
      [
        (2, store);
        ( 3,
          let+ size =
            one_of
              [
                map (fun n -> Fixed n) (int_range 0 4);
                map (fun n -> Up_to n) (int_range 1 4);
              ]
          and+ fuses = frequency [ (3, constant false); (1, constant true) ]
          and+ body = list ~size:(int_range 1 3) (item (depth - 1)) in
          Loop { size; fuses; body } );
      ]

let fbuf slot = Shape.param ~shape:[ Int 4096 ] slot Dtype.Float32

(* [kernel items] is the sink of [items]: each store writes the parameter of its
   own slot, from [1], at the sum of its enclosing ranges; a reading store loads
   parameter [0] ordered after the effect before it. *)
let kernel items =
  let slot = ref 0 and axis = ref 0 in
  let fresh r =
    incr r;
    !r
  in
  let rec effects ~defer outer items =
    let step (before, done_) item =
      let u, pending = place ~defer outer before item in
      ((if pending = [] then Some u else None), (u, pending) :: done_)
    in
    List.rev (snd (List.fold_left step (None, []) items))
  and place ~defer outer before = function
    | Store { reads } ->
        let at = List.fold_left Ops.add (Ops.int 0) outer in
        let value =
          match before with
          | Some u when reads ->
              Ops.load (Ops.index (Ops.after (fbuf 0) [ u ]) [ at ]) []
          | _ -> Ops.float ~dtype:Float32 1.0
        in
        (Ops.store (Ops.index (fbuf (fresh slot)) [ at ]) value, [])
    | Loop { size; fuses; body } ->
        let id = fresh axis in
        let size : Ops.sint =
          match size with
          | Fixed n -> Int n
          | Up_to n ->
              let name = Printf.sprintf "n%d" id in
              Sym
                (Ops.variable name (`Int Bigint.zero) (`Int (Bigint.of_int n)))
        in
        let r = Ops.range ~axis_type:Loop size [ id ] in
        let children = effects ~defer:fuses (r :: outer) body in
        let u = Ops.group (List.map fst children)
        and pending = r :: List.concat_map snd children in
        if defer then (u, pending) else (Ops.end_ u pending, [])
  in
  Ops.sink (List.map fst (effects ~defer:false [] items))

let kernels_gen =
  Gen.with_pp
    (fun ppf k -> Format.pp_print_string ppf (Graph.to_string k))
    (Gen.map kernel (Gen.list ~size:(Gen.int_range 1 3) (item 3)))

(* Generated operations: values that branches give, as an instruction set
   selects them. A step computes from two of the values it is given: those of
   the loops and branches it is in, and what the steps before it there made. A
   branch jumps on one of them, reads memory of its own, and writes what its
   last step makes over a register that holds another. A loop stores what its
   last step makes. *)
type step =
  | Sum of int * int
  | Branch of { test : int; common : int; body : step list }
  | Repeat of { trips : int; body : step list }

let rec step depth =
  let open Gen in
  let value = int_range 0 9 in
  let sum = map (fun (a, b) -> Sum (a, b)) (pair value value) in
  if depth = 0 then sum
  else
    let body = list ~size:(int_range 1 4) (step (depth - 1)) in
    let branch =
      let+ test = value and+ common = value and+ body = body in
      Branch { test; common; body }
    and repeat =
      let+ trips = int_range 1 4 and+ body = body in
      Repeat { trips; body }
    in
    frequency [ (2, sum); (3, branch); (1, repeat) ]

let operations steps =
  let count = ref 0 in
  let fresh () =
    incr count;
    !count
  in
  let zero = Ops.int ~dtype:Int32 0 in
  let input = Shape.param ~shape:[ Int 4 ] 0 Dtype.Int32 in
  let load ?(after = []) n =
    Ops.load (Ops.index (Ops.after input after) [ Ops.int ~dtype:Int32 n ]) []
  in
  let nth given k = List.nth given (k mod List.length given) in
  let rec made given steps = List.fold_left make given steps
  and make given = function
    | Sum (a, b) -> Ops.add (nth given a) (nth given b) :: given
    | Branch { test; common; body } ->
        let register =
          Shape.placeholder ~addrspace:Dtype.Reg ~slot:(fresh ()) [ 1 ]
            Dtype.Int32
        in
        let at deps = Ops.index (Ops.after register deps) [ zero ] in
        let first = Ops.store (at []) (nth given common) in
        let flags = Ops.ins ~dtype:Void zero "cmp" [ nth given test ] in
        let past = Ops.ins ~dtype:Void flags "jge" [] in
        let r = Ops.range ~dtype:Int32 (Int 1) [ fresh () ] in
        let r = Ops.replace r ~src:[ past ] in
        let x = List.hd (made (load ~after:[ r ] 2 :: given) body) in
        let last = Ops.store (at [ first; r ]) x in
        Ops.load (at [ Ops.end_ last [ r ] ]) [] :: given
    | Repeat { trips; body } ->
        let out = Shape.param ~shape:[ Int 4 ] (fresh ()) Dtype.Int32 in
        let r = Ops.range ~dtype:Int32 (Int trips) [ fresh () ] in
        let x = List.hd (made (r :: given) body) in
        let last = Ops.store (Ops.index out [ r ]) x in
        let left = Ops.after out [ Ops.end_ last [ r ] ] in
        Ops.load (Ops.index left [ zero ]) [] :: given
  in
  let store n x =
    let out = Shape.param ~shape:[ Int 64 ] (1000 + n) Dtype.Int32 in
    Ops.store (Ops.index out [ zero ]) x
  in
  Ops.sink (List.mapi store (made [ load 0; load 1 ] steps))

(* A branch in two loops that tests a value from outside them, where another
   that reads the counts of both is there already. *)
let tested_outside =
  let branch = Branch { test = 3; common = 0; body = [ Sum (0, 0) ] } in
  let inner = Repeat { trips = 2; body = [ Sum (0, 1); branch ] } in
  operations [ Repeat { trips = 2; body = [ inner ] } ]

let operations_gen =
  Gen.with_pp
    (fun ppf k -> Format.pp_print_string ppf (Graph.to_string k))
    (Gen.map operations (Gen.list ~size:(Gen.int_range 1 5) (step 3)))

(* The nodes of [nodes] that read [u], one for each source of theirs that is
   [u]. *)
let readers nodes u =
  let reading v =
    List.filter_map
      (fun s -> if s == u then Some v else None)
      (Ops.src_without_body v)
  in
  List.concat_map reading nodes

(* Which nodes of a kernel run in the range [r]: those that depend on it, and
   those that others alone which do read. *)
let runs_in nodes r =
  let readers = readers nodes and found = Ops.Tbl.create 64 in
  let visit u =
    let by_readers =
      match List.filter (( != ) r) (readers u) with
      | [] -> false
      | us -> List.for_all (Ops.Tbl.mem found) us
    in
    if u != r && (Ops.Nodes.mem r (Ops.ranges u) || by_readers) then
      Ops.Tbl.replace found u ()
  in
  List.iter visit (List.rev nodes);
  Ops.Tbl.mem found

(* A set that doesn't state how a processor runs a list, and one for a processor
   that holds [held] instructions, starts [starts] of them a cycle and takes
   [latency] cycles for each. *)
let unstated = Toy.isa { Toy.general = 16; vector = 16 }

let holding ~held ~starts ~latency =
  let latency = Fun.const latency in
  { unstated with pace = Some (Holds { latency; held; starts }) }

let with_registers general (isa : Isa.t) =
  { isa with files = (Toy.isa { Toy.general; vector = 0 }).files }

(* A set whose lists need no more registers than it has. *)
let roomy = with_registers 1000 unstated

(* Between a branch's range and its end stand only lines that run in it. *)
let branches_whole sink lines =
  let runs_in = runs_in (Ops.toposort ~calls:Skip sink) in
  let at = positions lines in
  let whole e =
    let r = Ops.nth e 1 in
    let first = at r in
    let body = List.take (at e - first - 1) (List.drop (first + 1) lines) in
    equal ~msg:"lines of others in a branch" (list Uops.uop) []
      (List.filter (Fun.negate (runs_in r)) body)
  in
  List.iter whole (List.filter Isa.gives_value lines)

let cover_operations sink =
  let nodes = Ops.toposort ~calls:Skip sink in
  let ends = List.filter Isa.gives_value nodes in
  let ranges_of e = Ops.Nodes.to_list (Ops.ranges (Ops.nth e 0)) in
  let is_in kind e =
    let is_around r = r != Ops.nth e 1 && Isa.is_branch r = kind in
    List.exists is_around (ranges_of e)
  in
  let after e e' =
    e != e' && List.memq e (Ops.toposort ~calls:Skip (Ops.nth e' 1))
  in
  let missed e =
    let r = Ops.nth e 1 in
    let is_missed r' = r' != r && not (Ops.Nodes.mem r' (Ops.ranges r)) in
    List.length (List.filter is_missed (ranges_of e))
  in
  cover "a branch whose test misses two ranges it is in"
    (List.exists (fun e -> missed e >= 2) ends);
  cover "a branch in a branch" (List.exists (is_in true) ends);
  cover "a branch in a loop" (List.exists (is_in false) ends);
  cover "a branch that tests what another gives"
    (List.exists (fun e -> List.exists (after e) ends) ends)

let compiled sink =
  Linearizer.linearize (Linearizer.add_control_flow (to_special (split sink)))

(* The ranges that run once or no time, whose bodies only the depth or the floor
   of one run places after the nodes around them: a variable size of at most 1,
   and a constant size of 0 or 1. *)
let cover_small_ranges k =
  let sizes =
    List.filter_map
      (fun u -> if Ops.op u = Op.Range then Some (Ops.nth u 0) else None)
      (Ops.toposort ~calls:Enter k)
  in
  let at_most_one u = Dtype.Value.(Ops.vmax u <= of_int 1) in
  let small o = List.exists (fun u -> Ops.op u = o && at_most_one u) sizes in
  cover "a range over a variable of at most 1" (small Op.Param);
  cover "a range of constant size 0 or 1" (small Op.Const)

let unsplit_kernels =
  List.map (fun name -> sink name "_unsplit") (recorded `Split)

(* A store of a call to custom code: the code's own nodes are its body, which
   the program does not list. *)
let calling =
  let code =
    Ops.native
      ~returns:(Ops.Like (Ops.float ~dtype:Float32 2.0))
      (Ops.Format "f({0})")
  in
  let value = Ops.call ~inline:true code [ Ops.float ~dtype:Float32 3.0 ] in
  Ops.sink [ Ops.store (Ops.index (fbuf 0) [ Ops.int 0 ]) value ]

let linearize_inputs =
  calling :: List.map (fun (name, _) -> sink name "") kernels

(* The order a kernel compiles to: its ends split, its loops chained, then
   linearized. *)
let loops =
  group "a linearized kernel"
    [
      prop "nests its loops" ~examples:unsplit_kernels kernels_gen (fun k ->
          loops_nest (compiled k));
      prop "runs a range's body inside its loop" ~examples:unsplit_kernels
        kernels_gen (fun k ->
          cover_small_ranges k;
          bodies_inside_loops (compiled k));
      prop "runs the rest outside each loop" ~examples:unsplit_kernels
        kernels_gen (fun k ->
          cover_small_ranges k;
          others_outside_loops (compiled k));
    ]

(* Tests *)

(* Two nodes of one operation and depth tie. Where the second of them, next to
   the first in [order], does not read it, either could come first. *)
let ties_by_structure order =
  let tie a b =
    Op.equal (Ops.op a) (Ops.op b)
    && (not (List.mem (Ops.op a) Op.[ Param; Buffer ]))
    && Ops.Nodes.cardinal (Ops.ranges a) = Ops.Nodes.cardinal (Ops.ranges b)
    && not (List.memq a (Ops.src_without_body b))
  in
  let rec check = function
    | a :: (b :: _ as rest) ->
        if tie a b then at_most int ~than:0 (Ops.compare_structure a b);
        check rest
    | _ -> ()
  in
  check order

let printing setting k =
  ignore (output ());
  Setting.context
    [
      B (Setting.debug_linearize, setting);
      B (Setting.no_color, true);
      B (Setting.tuple_order, false);
    ]
    (fun () -> ignore (Linearizer.linearize k));
  flush stdout;
  output ()

let linearize =
  group "linearize"
    [
      prop "is a topological order of the sink's nodes, the sink last"
        ~examples:linearize_inputs kernels_gen (fun k ->
          is_topological k (Linearizer.linearize k));
      prop "lists nodes that tie in the order of their structure"
        ~examples:linearize_inputs kernels_gen (fun k ->
          ties_by_structure (Linearizer.linearize k));
      prop "without tuple_order, is a topological order"
        ~examples:linearize_inputs kernels_gen (fun k ->
          toposorted (fun () -> is_topological k (Linearizer.linearize k)));
      group "without tuple_order, orders each kernel as its golden states"
        (Golden.cases "orders.golden" (fun cell ->
             equal Uops.uop
               (case "orders_output.golden" cell)
               (toposorted (fun () -> linear (case "orders_input.golden" cell))))
        :: List.map (fun (name, _) -> linearized name) kernels);
      group "under debug_linearize, prints each node as its golden states"
        [
          Golden.text "debug_linearize.golden" (fun () ->
              printing true (sink "dependent_loop_bound" ""));
        ];
      test "without debug_linearize, prints nothing" (fun () ->
          equal string "" (printing false (sink "dependent_loop_bound" "")));
    ]

(* Identities are ordered lexicographically, a prefix first, then axis types in
   declaration order, the greatest innermost: two identities that tie up to an
   axis type, or one that is a prefix of the other, still nest. *)
let untied_order () =
  let range axis_type id = Ops.range ~axis_type (Int 4) id in
  let u = Ops.store (Ops.index (fbuf 0) [ Ops.int 0 ]) (Ops.float 1.0) in
  let nests ~outer ~inner =
    equal Uops.uop
      (Ops.end_ (Ops.end_ u [ inner ]) [ outer ])
      (split (Ops.v Op.End ~src:[ u; outer; inner ]));
    equal Uops.uop
      (Ops.end_ (Ops.end_ u [ inner ]) [ outer ])
      (split (Ops.v Op.End ~src:[ u; inner; outer ]))
  in
  nests ~outer:(range Global [ 1 ]) ~inner:(range Loop [ 1 ]);
  nests ~outer:(range Loop [ 1 ]) ~inner:(range Loop [ 1; 0 ])

(* Ranges of every axis type, of identities that fall as the types rise, two
   parts each: the axis type decides the order before the identity. *)
let range_order () =
  let types =
    Ops.Axis_type.[ Global; Local; Warp; Weak; Loop; Upcast; Placeholder ]
  in
  let ranges =
    List.concat
      (List.mapi
         (fun i axis_type ->
           List.map
             (fun j -> Ops.range ~axis_type (Int 4) [ 10 - i; j ])
             [ 0; 1 ])
         types)
  in
  equal (list Uops.uop) ranges
    (List.stable_sort Ops.compare_range_arg (List.rev ranges));
  let u = Ops.v Op.Noop in
  equal Uops.uop
    (List.fold_left (fun e r -> Ops.end_ e [ r ]) u (List.rev ranges))
    (split (Ops.v Op.End ~src:(u :: List.rev ranges)))

let pm_split_ends =
  group "pm_split_ends"
    [
      group "splits each kernel's ends as its golden states"
        (Golden.cases "splits.golden" (fun cell ->
             equal Uops.uop
               (case "splits_output.golden" cell)
               (split (case "splits_input.golden" cell)))
        :: List.map split_kernel (recorded `Split));
      test "ranges of one identity and different axis types nest by axis type"
        untied_order;
      test "ranges nest by axis type, then identity" range_order;
      prop "leaves each end closing one range" ~examples:unsplit_kernels
        kernels_gen (fun k -> ends_are_single (split k));
      prop "is idempotent" ~examples:unsplit_kernels kernels_gen
        (Law.idempotent Uops.uop split);
      prop "closes the ranges it was given" kernels_gen (fun k ->
          let closed u =
            List.concat_map Ops.ended_ranges (Ops.toposort ~calls:Enter u)
            |> List.sort_uniq Ops.compare
          in
          equal (list Uops.uop) (closed k) (closed (split k)));
    ]

(* The pass by what each node depends on: a loop's children are the loops not
   yet nested that it depends on and that depend on its range. A branch that
   gives a value is not chained to the others, but runs in the loop. *)
let chained_by_dependences sink =
  let deps = Ops.Tbl.create 256 and nested = Ops.Tbl.create 64 in
  let subs = ref [] in
  let depends x u = List.memq u (Ops.Tbl.find deps x) in
  let after (x, y) =
    let r = Ops.nth y 1 in
    let bound = Ops.after (Ops.nth r 0) [ x ] in
    subs := (r, Ops.replace ~src:[ bound ] r) :: !subs
  in
  let visit u =
    let of_source s = Ops.Tbl.find deps s in
    let before =
      List.concat_map of_source (Ops.src_without_body u)
      |> List.fold_left (fun d x -> if List.memq x d then d else x :: d) []
      |> List.rev
    in
    let is_sink = Ops.op u = Op.Sink in
    if is_end u || is_sink then begin
      let is_child x =
        is_end x
        && (not (Ops.Tbl.mem nested x))
        && (is_sink || depends x (Ops.nth u 1))
      in
      let children = List.filter is_child before in
      List.iter (fun x -> Ops.Tbl.replace nested x ()) children;
      let operations, children = List.partition Isa.gives_value children in
      let is_outside x = not (depends (Ops.nth x 1) (Ops.nth u 1)) in
      if not is_sink then
        List.filter is_outside operations
        |> List.iter (fun x -> after (Ops.nth u 1, x));
      let siblings x = List.length (List.filter (depends x) children) in
      let order =
        List.stable_sort
          (fun x y -> Int.compare (siblings x) (siblings y))
          children
      in
      let first = if is_sink then order else Ops.nth u 1 :: order in
      if first <> [] then
        List.iter after
          (List.combine
             (List.take (List.length first - 1) first)
             (List.tl first))
    end;
    let own = is_end u || Ops.op u = Op.Range in
    Ops.Tbl.replace deps u (if own then before @ [ u ] else before)
  in
  List.iter visit (Ops.toposort ~calls:Skip sink);
  Ops.substitute ~calls:Skip ~pass:Fixed_point sink (List.rev !subs)

(* Two ends of one range. *)
let twice_ended () =
  let r = Ops.range ~axis_type:Loop (Int 4) [ 0 ] in
  let ended slot =
    Ops.end_
      (Ops.store (Ops.index (fbuf slot) [ r ]) (Ops.float ~dtype:Float32 1.))
      [ r ]
  in
  Ops.sink [ ended 1; ended 2 ]

let add_control_flow =
  group "add_control_flow"
    [
      group "chains each kernel's loops as its golden states"
        (Golden.cases "chains.golden" (fun cell ->
             equal Uops.uop
               (case "chains_output.golden" cell)
               (Linearizer.add_control_flow (case "chains_input.golden" cell)))
        :: List.map chained_kernel (recorded `Chain));
      test "a range that would run after a loop depending on it is rejected"
        (fun () ->
          rejects (fun () ->
              Linearizer.add_control_flow (Golden.sink "cyclic.golden")));
      test "a range that two ends close is rejected by name" (fun () ->
          raises_match
            (Exn.invalid_arg ~sub:"would run after a loop that depends on it")
            (fun () -> Linearizer.add_control_flow (twice_ended ())));
      prop "chains loops as their dependences do" ~examples:unsplit_kernels
        kernels_gen (fun k ->
          let k = split k in
          equal Uops.uop (chained_by_dependences k)
            (Linearizer.add_control_flow k));
      prop "chains the loops around operations, and leaves these where they are"
        ~examples:[ tested_outside ] operations_gen (fun k ->
          equal Uops.uop (chained_by_dependences k)
            (Linearizer.add_control_flow k));
    ]

(* What runs in a branch of instructions, the range bounded by a jump, beside
   what its readers alone decide. *)
let branches =
  let i32 n = Ops.int ~dtype:Int32 n in
  let buffer slot = Shape.param ~shape:[ Int 4 ] slot Dtype.Int32 in
  let at buf n = Ops.index buf [ i32 n ] in
  let imm n = Ops.ins (i32 n) "imm" [] in
  let flags = Ops.ins ~dtype:Void (imm 1) "cmp" [ imm 2 ] in
  let past = Ops.ins ~dtype:Void flags "jge" [] in
  let branch =
    Ops.replace (Ops.range ~dtype:Int32 (Int 1) [ 0 ]) ~src:[ past ]
  in
  let store out n x = Ops.store (at (Ops.after out [ branch ]) n) x in
  (* the places of [us] in a kernel whose branch stores [xs], and which stores
     [others] after it: before the branch, in it or after it *)
  let places us xs others =
    let body = Ops.group (List.mapi (store (buffer 0)) xs) in
    let others = List.mapi (fun n x -> Ops.store (at (buffer 1) n) x) others in
    let sink = Ops.sink (Ops.end_ body [ branch ] :: others) in
    let lines = Linearizer.linearize sink in
    let line u = Option.get (List.find_index (( == ) u) lines) in
    let first = line branch
    and last = Option.get (List.find_index (Ops.is Op.End) lines) in
    let place u =
      if line u < first then `Before else if line u < last then `In else `After
    in
    List.map place us
  in
  let place =
    Testable.make ~equal:( = ) ~pp:(fun ppf p ->
        Format.pp_print_string ppf
          (match p with `Before -> "before" | `In -> "in" | `After -> "after"))
  in
  group "branches"
    [
      test "what only a branch reads is in it" (fun () ->
          let seven = imm 7 in
          let next = Ops.ins seven "inc" [] in
          equal (list place) [ `In; `In ] (places [ seven; next ] [ next ] []));
      test "what others read too is outside" (fun () ->
          let seven = imm 7 in
          not_equal (list place) [ `In ] (places [ seven ] [ seven ] [ seven ]));
      test "an effect that a value in a branch is ordered after is outside"
        (fun () ->
          let left = Ops.store (at (buffer 2) 0) (imm 3) in
          let x = Ops.load (at (Ops.after (buffer 2) [ left ]) 0) [] in
          equal (list place) [ `Before; `In ] (places [ left; x ] [ x ] []));
      prop "only what runs in a branch that gives a value stands in it"
        ~examples:[ tested_outside ] operations_gen (fun k ->
          cover_operations k;
          let k = Linearizer.add_control_flow k in
          let lines = Linearizer.linearize k in
          is_topological k lines;
          loops_nest lines;
          branches_whole k lines);
      prop "it is a line of its block to by_need, and stays whole"
        ~examples:[ tested_outside ] operations_gen (fun k ->
          let k = Linearizer.add_control_flow k in
          let isa = holding ~held:8 ~starts:4 ~latency:2 in
          let lines =
            Linearizer.by_need ~threads:1 isa (Linearizer.linearize k)
          in
          is_topological k lines;
          loops_nest lines;
          branches_whole k lines);
      cases "a branch whose line another reads is refused"
        ~id:(function `Line -> "a line" | `Branch -> "a line of a branch")
        [ `Line; `Branch ]
        (fun reader ->
          let around n body x =
            let r =
              Ops.replace
                (Ops.range ~dtype:Int32 (Int 1) [ n ])
                ~src:[ Ops.nth branch 0 ]
            in
            let register =
              Shape.placeholder ~addrspace:Dtype.Reg ~slot:n [ 1 ] Dtype.Int32
            in
            let last = Ops.store (at (Ops.after register [ r ]) 0) x in
            (r :: body) @ [ last; Ops.end_ last [ r ] ]
          in
          let x = Ops.ins (i32 7) "imm" [] in
          let y = Ops.ins x "inc" [] in
          let read =
            match reader with `Line -> [ y ] | `Branch -> around 1 [ y ] y
          in
          raises_match
            (Exn.invalid_arg ~sub:"a line reads what only a branch computes")
            (fun () ->
              Linearizer.by_need ~threads:1 unstated (around 0 [ x ] x @ read)));
    ]

(* Binary operations over values that are lines of their own. *)
type tree = Leaf | Node of tree * tree

let rec pp_tree ppf = function
  | Leaf -> Format.pp_print_char ppf '.'
  | Node (a, b) -> Format.fprintf ppf "(%a%a)" pp_tree a pp_tree b

let tree =
  let rec of_depth n =
    if n = 0 then Gen.constant Leaf
    else
      let t = of_depth (n - 1) in
      Gen.one_of
        [
          Gen.constant Leaf; Gen.map (fun (a, b) -> Node (a, b)) (Gen.pair t t);
        ]
  in
  Gen.with_pp pp_tree (of_depth 6)

(* The fewest values held at once by an order that computes the tree, one
   operand whole and then the other. *)
let rec fewest = function
  | Leaf -> 1
  | Node (a, b) ->
      let a = fewest a and b = fewest b in
      Int.min (Int.max a (1 + b)) (Int.max b (1 + a))

(* The most values that the lines hold at once, each until its last reader. *)
let held lines =
  let is_read_after rest u =
    List.exists (fun v -> List.memq u (Ops.src v)) rest
  in
  let rec go most held = function
    | [] -> most
    | u :: rest ->
        let held = u :: held in
        let most = Int.max most (List.length held - 1) in
        let kept = List.filter (is_read_after rest) held in
        go (Int.max most (List.length kept)) kept rest
  in
  go 0 [] lines

let is_bound u =
  Op.Set.mem (Ops.op u)
    (Op.Set.of_list Op.[ Range; End; Backedge; If; Endif; Sink ])

(* The lines between the bounds of a list, and the bounds. *)
let blocks lines =
  let add u = function
    | now :: rest when not (is_bound u) -> (u :: now) :: rest
    | blocks -> [] :: [ u ] :: blocks
  in
  List.fold_right add lines [ [] ]

(* Instructions that read two of the forty before them, or none where one is
   missing, and a last one that reads those that no other does. *)
let web =
  let back = Gen.int_range 1 40 in
  let code = Gen.of_list ~pp:Format.pp_print_string [ "add"; "mul" ] in
  let entry = Gen.triple code back back in
  Gen.list ~size:(Gen.int_range 1 600) entry

let web_of entries =
  let add us (code, a, b) =
    let nth n = List.nth_opt us (n - 1) in
    let k = Ops.int ~dtype:Int32 (List.length us) in
    let u =
      match (nth a, nth b) with
      | Some a, Some b -> Ops.ins a code [ b ]
      | _ -> Ops.ins k "imm" []
    in
    if List.memq u us then us else u :: us
  in
  let us = List.fold_left add [] entries in
  let is_read u = List.exists (fun v -> List.memq u (Ops.src v)) us in
  let unread = List.filter (Fun.negate is_read) us in
  List.rev (Ops.ins ~dtype:Void (List.hd us) "store" unread :: us)

(* The same, each unread value stored alone. *)
let stores_of entries =
  let lines = web_of entries in
  let last = List.nth lines (List.length lines - 1) in
  let store u = Ops.ins ~dtype:Void u "store" [] in
  let unread = List.tl (Ops.src_without_body last) in
  List.filter (( != ) last) lines @ List.map store unread

let read_only_by =
  let every = Gen.int_range 1 12 in
  let lines = Testable.(list (make ~equal:( == ) ~pp:Ops.pp)) in
  group "work of one reader"
    [
      prop "is what is given, and what only its nodes read" ~count:200
        (Gen.triple web every every) (fun (entries, given, staying) ->
          let nodes = web_of entries in
          let nth n =
            let found = Ops.Tbl.create 16 in
            List.iteri
              (fun i u -> if i mod n = n - 1 then Ops.Tbl.replace found u ())
              nodes;
            Ops.Tbl.mem found
          in
          let is_given = nth given and stays = nth staying in
          let readers = readers nodes and uses = Linearizer.uses nodes in
          let found =
            Linearizer.read_only_by ~stays ~uses (List.filter is_given nodes)
          in
          let is_in u = Ops.Nodes.mem u found in
          let is_read_alone u =
            readers u <> [] && List.for_all is_in (readers u)
          in
          let others = List.filter (Fun.negate is_given) nodes in
          let is_named_twice u =
            match readers u with [ v; v' ] -> v == v' | _ -> false
          in
          cover "a node that others read alone" (List.exists is_in others);
          cover "one that its reader names twice"
            (List.exists (fun u -> is_in u && is_named_twice u) others);
          cover "one of them that stays"
            (List.exists (fun u -> is_read_alone u && stays u) others);
          let expected u = is_given u || (is_read_alone u && not (stays u)) in
          equal lines (List.filter expected nodes) (List.filter is_in nodes));
    ]

let by_need =
  let seed = Ops.ins (Ops.int ~dtype:Int32 0) "imm" [] in
  (* every leaf another instruction, numbered past [from], with one line that no
     line of it reads *)
  let lines_of ?(from = 0) t =
    let count = ref from and lines = ref [] in
    let add u =
      lines := u :: !lines;
      u
    in
    let rec go = function
      | Leaf ->
          incr count;
          add (Ops.ins (Ops.int ~dtype:Int32 !count) "imm" [])
      | Node (a, b) ->
          let a = go a in
          let b = go b in
          add (Ops.ins a "add" [ b ])
    in
    let u = go t in
    (List.rev (Ops.ins ~dtype:Void u "store" [] :: !lines), u)
  in
  let sorted us = List.sort Ops.compare us in
  let follows_sources lines =
    let seen = Ops.Tbl.create 64 in
    let is_ready u =
      let known s = Ops.Tbl.mem seen s || not (List.memq s lines) in
      let ready = List.for_all known (Ops.src u) in
      Ops.Tbl.replace seen u ();
      ready
    in
    List.filter (fun u -> not (is_ready u)) lines
  in
  (* [count] chains of [length] lines, the first lines of all, then the second,
     and a line that reads each. *)
  let chains count length =
    let start k = Ops.ins (Ops.int ~dtype:Int32 k) "imm" [] in
    let next u = Ops.ins u "inc" [] in
    let rec steps n us =
      if n = 1 then us @ List.map (fun u -> Ops.ins ~dtype:Void u "store" []) us
      else us @ steps (n - 1) (List.map next us)
    in
    steps length (List.init count start)
  in
  let lines = Testable.(list (make ~equal:( == ) ~pp:Ops.pp)) in
  group "by_need"
    [
      cases "chains run one after another where a set states nothing"
        ~id:(fun (count, length) -> Format.asprintf "%d of %d" count length)
        [ (2, 250); (200, 5) ]
        (fun (count, length) ->
          let after =
            Linearizer.by_need ~threads:1 unstated (chains count length)
          in
          equal int 1 (held after));
      cases "chains that a processor holds whole run beside each other"
        ~id:(fun (count, length) -> Format.asprintf "%d of %d" count length)
        [ (2, 9); (4, 4) ]
        (fun (count, length) ->
          let isa = holding ~held:20 ~starts:2 ~latency:1 in
          let after = Linearizer.by_need ~threads:1 isa (chains count length) in
          equal int count (held after));
      cases "chains that more registers would hold run one after another"
        ~id:(fun registers -> Format.asprintf "4 in %d" registers)
        [ 3; 4 ]
        (fun registers ->
          let isa =
            with_registers registers (holding ~held:20 ~starts:2 ~latency:1)
          in
          let after = Linearizer.by_need ~threads:1 isa (chains 4 4) in
          equal int (if registers < 4 then 1 else 4) (held after));
      cases "longer chains run beside each other, as many as keep it busy"
        ~id:(fun (count, starts, latency, _) ->
          Format.asprintf "%d, %d a cycle, %d cycles each" count starts latency)
        [ (8, 1, 1, 1); (8, 2, 1, 2); (8, 2, 2, 4); (8, 4, 1, 4); (3, 4, 1, 3) ]
        (fun (count, starts, latency, at_once) ->
          let isa = holding ~held:20 ~starts ~latency in
          let after = Linearizer.by_need ~threads:1 isa (chains count 60) in
          equal int at_once (held after));
      (* The processor starts all it holds in 10 cycles. Cut 10 cycles before
         their ends, again and again, the long chain has 20 lines left where the
         short one has none. *)
      cases "what must end first is listed first, wherever it is given"
        ~id:(fun long_first -> if long_first then "last" else "first")
        [ true; false ]
        (fun long_first ->
          let chain code length =
            let next us _ = Ops.ins (List.hd us) code [] :: us in
            let start = Ops.ins (Ops.int ~dtype:Int32 length) code [] in
            let us =
              List.fold_left next [ start ] (List.init (length - 1) Fun.id)
            in
            List.rev (Ops.ins ~dtype:Void (List.hd us) "store" [] :: us)
          in
          let long = chain "long" 60 and short = chain "short" 40 in
          let isa = holding ~held:20 ~starts:2 ~latency:1 in
          let after =
            Linearizer.by_need ~threads:1 isa
              (if long_first then long @ short else short @ long)
          in
          let expected =
            let slice n us = List.take 10 (List.drop n us) in
            let round n = slice n short @ slice (n + 20) long in
            List.take 20 long @ List.concat_map round [ 0; 10; 20 ]
          in
          equal lines expected (List.take 80 after));
      (* Three chains of 10 instructions keep the processor busy, and two would
         if their constants counted. *)
      test "lines that are no instruction do not make a chain long" (fun () ->
          let chain k =
            let start = Ops.ins (Ops.int ~dtype:Int32 k) "imm" [] in
            let next (u, lines) n =
              let constant = Ops.int ((100 * k) + n) in
              let u = Ops.ins u "add" [ constant ] in
              (u, u :: constant :: lines)
            in
            let u, lines =
              List.fold_left next (start, [ start ]) (List.init 8 Fun.id)
            in
            List.rev (Ops.ins ~dtype:Void u "store" [] :: lines)
          in
          let isa = holding ~held:30 ~starts:3 ~latency:1 in
          let after =
            Linearizer.by_need ~threads:1 isa
              (List.concat_map chain [ 1; 2; 3 ])
          in
          equal int 3 (held (List.filter (Ops.is Op.Call) after)));
      prop "each line of a graph comes once, after its sources" ~count:200 web
        (fun entries ->
          let before = web_of entries in
          let isa = holding ~held:20 ~starts:4 ~latency:2 in
          let after = Linearizer.by_need ~threads:1 isa before in
          cover "computations beside each other"
            (not
               (List.equal ( == )
                  (Linearizer.by_need ~threads:1 unstated before)
                  after));
          equal lines (sorted before) (sorted after);
          equal lines [] (follows_sources after));
      prop "stores that no line reads keep the order they have by need"
        ~count:200 web (fun entries ->
          let before = stores_of entries in
          let isa = holding ~held:20 ~starts:4 ~latency:2 in
          let need = Linearizer.by_need ~threads:1 unstated before in
          let after = Linearizer.by_need ~threads:1 isa before in
          let stores = List.filter (fun u -> Ops.dtype u = Dtype.Void) in
          cover "stores that other lines come between"
            (List.length (stores need) > 1 && not (List.equal ( == ) need after));
          equal lines (stores need) (stores after));
      (* Two registers are too few for an operation on two others. *)
      prop "a group's stores keep its order where registers allow" ~count:200
        (Gen.pair
           (Gen.list ~size:(Gen.int_range 2 5) tree)
           (Gen.of_list ~pp:Format.pp_print_int [ 2; 1000 ]))
        (fun (trees, registers) ->
          let lines_of k t = fst (lines_of ~from:(100 * k) t) in
          let each = List.concat (List.mapi lines_of trees) in
          let is_store u = Ops.dtype u = Dtype.Void in
          let stores = List.filter is_store each in
          let isa =
            with_registers registers (holding ~held:2000 ~starts:4 ~latency:1)
          in
          let listed isa =
            Linearizer.by_need ~threads:1 isa (each @ [ Ops.group stores ])
            |> List.filter (Fun.negate Ops.is_group)
          in
          let need = listed unstated and after = listed isa in
          let is_upward us =
            List.equal ( == ) stores (List.filter is_store us)
          in
          let has_room = registers = 1000 in
          cover "room, and another order by need"
            (has_room && not (is_upward need));
          cover "no room" ((not has_room) && held need > registers);
          let found =
            let lines = each @ [ Ops.group stores ] in
            Linearizer.reads_outside ~threads:1 isa ~lines
          in
          if has_room then equal lines stores (List.filter is_store after)
          else at_most int ~than:(found need) (found after));
      prop "lines held whole read no more from outside than by need" ~count:100
        web (fun entries ->
          let before = stores_of entries in
          let registers = 20 in
          let isa =
            with_registers registers (holding ~held:2000 ~starts:1 ~latency:1)
          in
          let need = Linearizer.by_need ~threads:1 unstated before in
          let after = Linearizer.by_need ~threads:1 isa before in
          cover "another order" (not (List.equal ( == ) need after));
          let found = Linearizer.reads_outside ~threads:1 isa ~lines:before in
          cover "more than fit" (found need > 0);
          at_most int ~than:(found need) (found after));
      prop "a tree holds the fewest values at once" ~count:200 tree (fun t ->
          let before, _ = lines_of t in
          cover "an operand that needs more than the one before it"
            (held before > fewest t);
          equal int (fewest t)
            (held (Linearizer.by_need ~threads:1 unstated before)));
      cases "each line stays between the same bounds, after its sources"
        ~id:Fun.id (recorded `Chain) (fun name ->
          let before = Linearizer.linearize (sink name "_chained") in
          let isa = holding ~held:20 ~starts:4 ~latency:2 in
          let after = Linearizer.by_need ~threads:1 isa before in
          equal (list lines)
            (List.map sorted (blocks before))
            (List.map sorted (blocks after));
          equal lines [] (follows_sources after));
      test "a buffer comes before what another line computes" (fun () ->
          let register =
            Shape.placeholder ~addrspace:Dtype.Reg ~slot:0 [ 1 ] Dtype.Int32
          in
          let next = Ops.ins seed "inc" [] in
          let store = Ops.ins ~dtype:Void next "store" [ register ] in
          let after =
            Linearizer.by_need ~threads:1 unstated
              [ seed; register; next; store ]
          in
          equal lines [ register ] (List.take 1 after));
    ]

(* Lists for [by_wait]: what each entry adds to a list, reading values by their
   place among those made before it. *)
type entry =
  | Made of int * int list (* kind, operands *)
  | Two of int (* two results of one operand *)
  | Pick of int * int * int (* two values, and one compared to the first *)
  | Store of int
  | Each of int * int (* a value, and how many lines read it, each stored *)
  | Set of int * int (* one of the register buffers, a value *)
  | Get of int
  | Few of int (* a value in one of few registers, of one operand *)
  | Pair of int (* one in two registers, of one operand, and its second half *)
  | Arm of int * int (* a value, or by a branch one computed from another *)
  | Loop of entry list

let rec pp_entry ppf = function
  | Made (kind, xs) ->
      Format.fprintf ppf "@[made%d(%a)@]" kind
        Format.(pp_print_list ~pp_sep:pp_print_space pp_print_int)
        xs
  | Two x -> Format.fprintf ppf "two %d" x
  | Pick (a, b, c) -> Format.fprintf ppf "pick %d %d %d" a b c
  | Store x -> Format.fprintf ppf "store %d" x
  | Each (x, n) -> Format.fprintf ppf "each %d %d" x n
  | Set (k, x) -> Format.fprintf ppf "set %d %d" k x
  | Get k -> Format.fprintf ppf "get %d" k
  | Few x -> Format.fprintf ppf "few %d" x
  | Pair x -> Format.fprintf ppf "pair %d" x
  | Arm (a, b) -> Format.fprintf ppf "arm %d %d" a b
  | Loop entries -> Format.fprintf ppf "@[<2>loop {%a}@]" pp_entries entries

and pp_entries ppf = Format.(pp_print_list ~pp_sep:pp_print_space pp_entry) ppf

type waits = {
  entries : entry list;
  cycles : int list; (* of each kind of instruction *)
  busy : int list; (* of each kind, on the way to memory *)
  launch : int; (* its workgroups *)
}

let kinds = 4

let pp_waits ppf { entries; cycles; busy; launch } =
  let ints = Format.(pp_print_list ~pp_sep:pp_print_space pp_print_int) in
  Format.fprintf ppf "@[<v>%a@,cycles %a@,busy %a@,launch %d@]" pp_entries
    entries ints cycles ints busy launch

(* One block, of values in the few registers that later lines read. *)
let crowded =
  let open Gen in
  let index = int_range 0 9 in
  let sum = map (fun (k, (x, y)) -> Made (k, [ x; y ])) in
  let entry =
    frequency
      [
        (4, map (fun x -> Few x) index);
        (3, sum (pair (int_range 0 (kinds - 1)) (pair index index)));
        (3, map (fun x -> Store x) index);
        (2, map (fun (k, x) -> Set (k, x)) (pair (int_range 0 1) index));
        (1, map (fun k -> Get k) (int_range 0 1));
      ]
  in
  let+ entries = list ~size:(int_range 8 16) entry in
  let each n = List.init kinds (Fun.const n) in
  { entries; cycles = each 1; busy = each 0; launch = 1 }

let waits =
  let open Gen in
  let index = int_range 0 9 in
  let made =
    let+ kind = int_range 0 (kinds - 1)
    and+ xs = list ~size:(int_range 0 2) index in
    Made (kind, xs)
  in
  let straight =
    [
      (8, made);
      (2, map (fun x -> Two x) index);
      (2, map (fun (a, b, c) -> Pick (a, b, c)) (triple index index index));
      (3, map (fun x -> Store x) index);
      (1, map (fun (k, x) -> Set (k, x)) (pair (int_range 0 1) index));
      (1, map (fun k -> Get k) (int_range 0 1));
      (4, map (fun x -> Few x) index);
      (2, map (fun x -> Pair x) index);
      (2, map (fun (a, b) -> Arm (a, b)) (pair index index));
    ]
  in
  let rec entries depth =
    let loop () = map (fun entries -> Loop entries) (entries (depth - 1)) in
    (* A sum: each trip reads a buffer, and writes it for the next. *)
    let sum () =
      let+ k = int_range 0 1
      and+ x = index
      and+ entries = entries (depth - 1) in
      Loop ((Get k :: entries) @ [ Set (k, x) ])
    in
    let loops = if depth = 0 then [] else [ (1, loop ()); (1, sum ()) ] in
    let most = if depth = 2 then 14 else 4 in
    list ~size:(int_range 0 most) (frequency (loops @ straight))
  in
  let launch = of_list [ 1; 2; 3; 4; 6; 12 ] in
  let any =
    let+ entries = entries 2
    and+ launch = launch
    and+ cycles = list ~size:(constant kinds) (of_list [ 1; 2; 7; 40 ])
    and+ busy = list ~size:(constant kinds) (of_list [ 0; 0; 1; 3; 20 ]) in
    { entries; cycles; busy; launch }
  in
  (* Where no line waits, only kept sources bring lines up, which costs the
     readers of one value registers and those within a branch none. *)
  let without_wait =
    let each = map (fun (x, n) -> Each (x, n)) (pair index (int_range 2 4)) in
    let arm = map (fun x -> Arm (x, x)) index in
    let+ each = each
    and+ arm = arm
    and+ launch = launch
    and+ more = list ~size:(int_range 0 2) (one_of [ each; arm ]) in
    let entries = each :: arm :: more in
    let each n = List.init kinds (Fun.const n) in
    { entries; cycles = each 1; busy = each 0; launch }
  in
  with_pp pp_waits (frequency [ (2, any); (1, without_wait) ])

(* As [waits], and lines that ask for registers while a thread waits: a sum of
   two or three values that could come up beside a slow line, slow lines that
   could all start before the first is read, and those of a branch. *)
let waits_and_sums =
  let open Gen in
  let slow_ones entries launch =
    { entries; cycles = [ 1; 40; 1; 1 ]; busy = [ 0; 0; 0; 0 ]; launch }
  in
  let launch = of_list [ 6; 12 ] in
  let sum =
    let+ width = int_range 2 3 and+ launch = launch in
    let values = List.init width (Fun.const (Made (0, []))) in
    let sum = [ Made (0, List.init width Fun.id); Store 0 ] in
    let slow = [ Made (1, []); Made (0, [ 0 ]); Store 0 ] in
    slow_ones (slow @ values @ sum) launch
  in
  let starts =
    let slow = [ Made (1, []); Made (0, [ 0 ]); Store 0 ] in
    let+ count = int_range 2 5 and+ launch = launch in
    slow_ones (List.concat (List.init count (Fun.const slow))) launch
  in
  let branch = map (slow_ones [ Arm (0, 0); Store 0 ]) launch in
  frequency [ (6, waits); (2, sum); (2, starts); (1, branch) ]

(* The list of [entries], each line after its sources, and all that a register
   buffer holds read before it is written again. *)
let few = { Toy.predicates = 1; scalars = 4; tokens = 1 }

let list_of machine entries =
  let lines = ref [] and seen = Ops.Tbl.create 64 and count = ref 0 in
  let rec line u =
    if not (Ops.Tbl.mem seen u) then begin
      Ops.Tbl.replace seen u ();
      List.iter line (Ops.src_without_body u);
      lines := u :: !lines
    end
  in
  let next () =
    incr count;
    !count
  in
  let fresh () = Ops.int ~dtype:Int32 (next ()) in
  (* What tells an instruction from its equals. One listed ahead lets the
     instruction follow any line. *)
  let ahead () =
    let id = fresh () in
    line id;
    id
  in
  let any = Isa.one_of (Toy.general machine) in
  let made ?(id = fresh ()) name regs xs =
    let u = Ops.ins ~regs id name xs in
    line u;
    u
  in
  let store ?(id = fresh ()) u = line (Ops.ins ~dtype:Void id "store" [ u ]) in
  let buffer k =
    Shape.placeholder ~slot:(-1 - k) ~addrspace:Reg [ 1 ] Dtype.Int32
  in
  (* What the next write of each buffer comes after, and the next read. *)
  let read = Array.make 2 [] and written = Array.make 2 [] in
  let set k x =
    let u = Toy.set machine (buffer k) (Ops.after x (read.(k) @ written.(k))) in
    line u;
    read.(k) <- [];
    written.(k) <- [ u ]
  in
  let pick us k = List.nth us (k mod List.length us) in
  let rec add us = function
    | Made (kind, xs) ->
        made ("m" ^ string_of_int kind) [ any ] (List.map (pick us) xs) :: us
    | Two x ->
        let u = made "m0" [ any; any ] [ pick us x ] in
        let second = Isa.result u 1 in
        line second;
        u :: second :: us
    | Pick (a, b, c) ->
        let flags = Toy.cmp (pick us a) (pick us c) in
        made "m1" [ any ] [ pick us a; pick us b; flags ] :: us
    | Store x ->
        store (pick us x);
        us
    | Each (x, n) ->
        let ids = List.init n (fun _ -> (ahead (), ahead ())) in
        let read (id, stored) =
          store ~id:stored (made ~id "m0" [ any ] [ pick us x ])
        in
        List.iter read ids;
        us
    | Set (k, x) ->
        set k (pick us x);
        us
    | Get k ->
        let u =
          Isa.copy
            (Ops.after (buffer k) (Ops.after (fresh ()) [] :: written.(k)))
        in
        line u;
        read.(k) <- u :: read.(k);
        u :: us
    | Few x ->
        let one = Isa.one_of (Toy.predicates few) in
        made "m2" [ one ] [ pick us x ] :: us
    | Pair x ->
        let run = Isa.one_of (Toy.aligned 2 (Toy.general machine)) in
        let u = made "m3" [ run ] [ pick us x ] in
        let half = Isa.part u 1 in
        line half;
        u :: half :: us
    | Arm (a, b) ->
        let buf =
          Shape.placeholder
            ~slot:(-3 - next ())
            ~addrspace:Reg [ 1 ] Dtype.Int32
        in
        line buf;
        let start = Toy.set machine buf (pick us a) in
        line start;
        let flags = Toy.cmp (pick us b) (pick us a) in
        let past = Ops.ins ~dtype:Void (fresh ()) "jge" [ flags ] in
        line past;
        let r = Ops.range ~axis_type:Loop (Int 1) [ next () ] in
        let r = Ops.replace r ~src:[ past ] in
        line r;
        let within x = Ops.after x [ r ] in
        let id = ahead () in
        let ids = List.init 3 (fun _ -> ahead ()) in
        let one = made "m1" [ any ] [ within (pick us b) ] in
        let two = made ~id "m0" [ any ] [ one ] in
        (* All three could come up beside [one], and take a register each. *)
        let add sum id =
          let three = made ~id "m3" [ any ] [ within (pick us a) ] in
          made "m2" [ any ] [ sum; three ]
        in
        let other = List.fold_left add two ids in
        let last = Toy.set machine buf (Ops.after other [ start; r ]) in
        line last;
        let e = Ops.end_ last [ r ] in
        line e;
        let u = Isa.copy (Ops.after buf [ e ]) in
        line u;
        u :: us
    | Loop entries ->
        let r = Ops.range ~axis_type:Loop (Int 3) [ next () ] in
        line r;
        ignore (List.fold_left add us entries);
        line (Ops.end_ (Ops.v Op.Noop) [ r ]);
        us
  in
  List.iter (fun k -> line (buffer k)) [ 0; 1 ];
  let first = made "m0" [ any ] [] in
  List.iter (fun k -> set k first) [ 0; 1 ];
  ignore (List.fold_left add [ first ] entries);
  line (Ops.sink [ first ]);
  List.rev !lines

(* [lines], each branch that gives a value as one row of its lines, those within
   it in the order that [body] gives, and each other line as a row. *)
let rec rows ~body = function
  | r :: rest when Isa.is_branch r ->
      let ends u = Isa.gives_value u && Ops.nth u 1 == r in
      let n = Option.get (List.find_index ends rest) in
      let own = (r :: body (List.take n rest)) @ [ List.nth rest n ] in
      own :: rows ~body (List.drop (n + 1) rest)
  | u :: rest -> [ u ] :: rows ~body rest
  | [] -> []

(* The units that a line of [lines] reads and writes, and those of each file
   that hold a value between the rows [before] of [lines], the last first, and
   the rows [after]: a path from there reads each before it writes it. An
   instruction reads its sources, and a line what a compare or a jump listed
   again before it reads. Last, the units that are one value with a unit: its
   register's if no line names a part of that. *)
let units (isa : Isa.t) lines =
  let is_again u =
    match Isa.code u with Some ("cmp" | "jge") -> true | _ -> false
  in
  let rec operands u =
    let of_source s =
      if is_again s then operands s else if Ops.is Op.Call u then [ s ] else []
    in
    List.concat_map of_source (Ops.src_without_body u)
  in
  let whole r = match Isa.part_of r with Some (r, _, _) -> r | None -> r in
  (* The first of the numbers that each register's units go by, and one that it
     may be. *)
  let registers = Ops.Tbl.create 64 and count = ref 0 in
  let state (d : Isa.defined) =
    let r = whole d.name and choice = List.hd d.choices in
    if not (Ops.Tbl.mem registers r) then begin
      Ops.Tbl.replace registers r (!count, choice);
      count := !count + Isa.units choice
    end
  in
  List.iter (fun u -> List.iter state (Isa.defined isa u)) lines;
  let units name =
    match (Ops.Tbl.find_opt registers (whole name), Isa.part_of name) with
    | None, _ -> []
    | Some (first, _), Some (_, k, n) -> List.init n (fun i -> first + k + i)
    | Some (first, r), None -> List.init (Isa.units r) (fun i -> first + i)
  in
  let read s = Option.fold (Isa.vdef s) ~none:[] ~some:units in
  let write (d : Isa.defined) = units d.name in
  let named = Ops.Tbl.create 64 in
  let name u =
    let reads = List.concat_map read (operands u) in
    Ops.Tbl.replace named u (reads, List.concat_map write (Isa.defined isa u))
  in
  List.iter name lines;
  let slot r = (Ops.param_arg_of r).slot in
  let units_in (file : Isa.file) =
    let is_in r = List.exists (fun r' -> slot r' = slot r) file.registers in
    let add name (_, r) found = if is_in r then units name @ found else found in
    Ops.Tbl.fold add registers []
  in
  let files = List.map units_in (isa.files 1) in
  let held before after =
    let lines = Array.of_list (List.concat (List.rev before @ after)) in
    let place = Ops.Tbl.create 64 and ends = Ops.Tbl.create 8 in
    let find i u =
      Ops.Tbl.replace place u i;
      if Ops.is Op.End u then Ops.Tbl.replace ends (Ops.nth u 1) i
    in
    Array.iteri find lines;
    let next i =
      let u = lines.(i) in
      if Isa.is_branch u then [ i + 1; Ops.Tbl.find ends u + 1 ]
      else if Ops.is Op.End u && not (Isa.is_branch (Ops.nth u 1)) then
        [ i + 1; Ops.Tbl.find place (Ops.nth u 1) + 1 ]
      else [ i + 1 ]
    in
    let is_held unit =
      let met = Array.make (Array.length lines) false in
      let rec is_read i =
        if i = Array.length lines || met.(i) then false
        else begin
          met.(i) <- true;
          let reads, writes = Ops.Tbl.find named lines.(i) in
          List.mem unit reads
          || ((not (List.mem unit writes)) && List.exists is_read (next i))
        end
      in
      is_read (List.length (List.concat before))
    in
    List.map (List.filter is_held) files
  in
  let is_split r =
    let is_part name =
      match Isa.part_of name with Some (w, _, _) -> w == r | None -> false
    in
    let names_part u =
      List.exists is_part (List.filter_map Isa.vdef (operands u))
      || List.exists
           (fun (d : Isa.defined) -> is_part d.name)
           (Isa.defined isa u)
    in
    List.exists names_part lines
  in
  let split = Ops.Tbl.create 64 in
  Ops.Tbl.iter (fun r _ -> Ops.Tbl.replace split r (is_split r)) registers;
  let value unit =
    let add r (first, choice) found =
      let all = List.init (Isa.units choice) (fun i -> first + i) in
      if List.mem unit all && not (Ops.Tbl.find split r) then all else found
    in
    Ops.Tbl.fold add registers [ unit ]
  in
  (Ops.Tbl.find named, held, value)

(* How many units of each file hold a value there. *)
let held isa lines =
  let _, held, _ = units isa lines in
  fun before after -> List.map List.length (held before after)

(* The most units of each file held after one of [rows]. *)
let most_held (isa : Isa.t) rows =
  let held = held isa (List.concat rows) in
  let rec at_most most before = function
    | [] -> most
    | u :: after ->
        let before = u :: before in
        at_most (List.map2 Int.max most (held before after)) before after
  in
  let none = List.map (Fun.const 0) (isa.files 1) in
  at_most none [] rows

let one_by_one = List.map (fun u -> [ u ])

(* How many reads of [rows], an order of [lines], find their value outside of
   the registers, and whether one stays outside while its file has a register
   free. A row reads and writes as one line. A file is the units in its
   registers, the last named first, and those outside of them. A line that is
   the last to hold a register, as the end of a loop whose next trip reads it,
   reads it too. *)
let reads_outside (isa : Isa.t) ~lines rows =
  let named, held, value = units isa lines in
  let without us = List.filter (fun u -> not (List.mem u us)) in
  let rec make_room size (inside, outside) =
    match List.rev inside with
    | last :: _ when List.length inside > size ->
        let us = value last in
        make_room size (without us inside, us @ outside)
    | _ -> (inside, outside)
  in
  let sizes =
    List.map (fun (f : Isa.file) -> List.length f.registers) (isa.files 1)
  in
  (* [us] are named, of which a file has some inside and some outside. *)
  let name size us (inside, outside) =
    make_room size (List.sort compare us @ without us inside, without us outside)
  in
  let place row size (before, after) file =
    let reads, writes = List.split (List.map named row) in
    let reads = List.concat reads and writes = List.concat writes in
    let is_read r = List.mem r reads || not (List.mem r after) in
    let is_held r = List.mem r after in
    let read = List.filter is_read before in
    let found = List.filter (fun r -> List.mem r (snd file)) read in
    let inside, outside = name size read file in
    let kept = (List.filter is_held inside, List.filter is_held outside) in
    (List.length found, name size (List.filter is_held writes) kept)
  in
  let rec go found waits before files = function
    | [] -> (found + List.length (List.concat_map snd files), waits)
    | row :: after ->
        let held_before = held before (row :: after) in
        let held_after = held (row :: before) after in
        let placed =
          List.map2 (place row) sizes (List.combine held_before held_after)
          |> List.map2 (fun file place -> place file) files
        in
        let found = List.fold_left (fun n (k, _) -> n + k) found placed in
        let files = List.map snd placed in
        let is_free size (inside, outside) =
          outside <> [] && List.length inside < size
        in
        let waits = waits || List.exists2 is_free sizes files in
        go found waits (row :: before) files after
  in
  let at_start us = (List.rev (List.sort compare us), []) in
  go 0 false [] (List.map at_start (held [] rows)) rows

(* The order of the lines of [need], one block by need and its end, that
   [by_need]'s documentation states for a list past its file, every line that
   may come next weighed at each step. *)
let ended_first isa need =
  let named, held, _ = units isa need in
  let last, need = List.partition is_bound need in
  let holds u = Ops.dtype u <> Dtype.Void && not (Ops.is_literal u) in
  let sources u = List.filter (fun s -> List.memq s need) (Ops.src u) in
  let needs = Ops.Tbl.create 64 in
  let need_of u = Ops.Tbl.find needs u in
  let operands u =
    List.stable_sort
      (fun a b -> Int.compare (need_of b) (need_of a))
      (sources u)
  in
  let count u =
    let own = Bool.to_int (holds u) in
    let add (before, most) s =
      (before + Bool.to_int (holds s), Int.max most (before + need_of s))
    in
    let _, most = List.fold_left add (0, 0) (operands u) in
    Ops.Tbl.replace needs u (Int.max own most)
  in
  List.iter count need;
  let is_read u = List.exists (fun v -> List.memq u (sources v)) need in
  let without us = List.filter (fun u -> not (List.memq u us)) in
  let held placed left =
    List.concat (held (List.map (fun u -> [ u ]) placed) [ left; last ])
  in
  (* The lines of [left] that [us] take, and they, the last first. *)
  let computation left us =
    let rec add listed u =
      if List.memq u listed || not (List.memq u left) then listed
      else u :: List.fold_left add listed (operands u)
    in
    List.fold_left add [] us
  in
  let rec go placed left =
    let before = held placed left in
    let ends_a_read u =
      let reads, _ = named u in
      let after = held (u :: placed) (without [ u ] left) in
      let is_ended r = List.mem r before && not (List.mem r after) in
      List.exists is_ended reads && List.length after <= List.length before
    in
    let may_come =
      List.filter (fun u -> (not (is_read u)) || ends_a_read u) left
    in
    let weigh u =
      let us = computation left [ u ] in
      let is_other v = v != u && List.memq v may_come in
      if List.exists is_other us then None
      else Some (List.length (held (us @ placed) (without us left)), us)
    in
    match List.filter_map weigh may_come with
    | [] -> List.rev_append placed last
    | first :: rest ->
        let least a b = if fst b < fst a then b else a in
        let _, us = List.fold_left least first rest in
        go (us @ placed) (without us left)
  in
  let first = computation need (List.filter (Ops.is Op.Buffer) need) in
  go first (without first need)

(* The registers of each file that a thread may hold in the lists that [by_wait]
   makes of [lines], or as many as it holds in [lines]: those that a launch of
   [workgroups] lets it, then all that the files have. *)
let room ~workgroups (isa : Isa.t) lines =
  let size (f : Isa.file) = List.length f.registers in
  match isa.pace with
  | Some (Waits { room; _ }) ->
      let held = most_held isa (one_by_one lines) in
      let had = List.map size (isa.files 1) in
      let let_by_launch =
        List.map2 Int.min had (room lines ~workgroups ~threads:1 held)
      in
      (List.map2 Int.max held let_by_launch, List.map2 Int.max held had)
  | _ -> invalid_arg "no thread waits"

(* The line whose write each line of [lines] reads, by unit. *)
let writers isa lines =
  let named, _, _ = units isa lines in
  let last = Hashtbl.create 16 in
  let read u =
    let reads, writes = named u in
    let read = List.map (fun r -> Hashtbl.find_opt last r) reads in
    List.iter (fun r -> Hashtbl.replace last r u) writes;
    (u, read)
  in
  List.map read lines

(* Whether two lines of [lines] between the same two bounds write one unit. *)
let writes_again isa lines =
  let named, _, _ = units isa lines in
  let rec go written = function
    | [] -> false
    | u :: rest when is_bound u -> go [] rest
    | u :: rest ->
        let _, writes = named u in
        List.exists (fun r -> List.mem r written) writes
        || go (writes @ written) rest
  in
  go [] lines

(* The order that [by_wait]'s documentation states, a row at a time, where
   [body] orders a branch's lines and files hold [sizes]. [refused] is told
   where a thread waits while a line that would not wait lacks registers of a
   file that [grows]. *)
let one_order ~body ~sizes ~grows ~refused (isa : Isa.t) lines =
  let latency, busy, kept =
    match isa.pace with
    | Some (Waits { latency; busy; kept; _ }) -> (latency, busy, kept)
    | _ -> invalid_arg "no thread waits"
  in
  let held = held isa lines in
  let is_compare c =
    let reads u =
      Ops.is Op.Call u
      && Option.equal ( == ) (Isa.compare_of (Ops.src_without_body u)) (Some c)
    in
    List.exists reads lines
  in
  let is_effect u =
    Ops.is Op.Call u && Ops.dtype u = Dtype.Void && not (is_compare u)
  in
  let line_after u v =
    List.memq v (Ops.src_without_body u) || (is_effect u && is_effect v)
  in
  let comes_after u v = List.exists (fun u -> List.exists (line_after u) v) u in
  let every = List.map (Fun.const true) sizes in
  let instructions u = List.length (List.filter (Ops.is Op.Call) u) in
  let starts_block = function [ u ] -> is_bound u | _ -> false in
  let all = rows ~body lines in
  (* [served] is the cycle from which the way to memory is free. *)
  let rec go placed ends ~served clock = function
    | [] -> List.concat (List.rev placed)
    | u :: rest when starts_block u -> go (u :: placed) [] ~served:0 0 rest
    | left -> (
        let block = List.take_while (Fun.negate starts_block) left in
        let after =
          let after j =
            let passed = List.rev (List.take j left) in
            lazy (held (passed @ placed) (List.drop j left))
          in
          Array.init (List.length block) after
        in
        (* Whether each of [files] has room for [u], the [i]th of [block],
           next. *)
        let fits files i u =
          let then_ = held (u :: placed) (List.filter (( != ) u) left) in
          let adds = List.map2 ( - ) then_ (Lazy.force after.(0)) in
          let has_room (asked, size) (held, n) =
            (not asked) || n <= 0 || held + n <= size
          in
          let is_open j =
            let after = Lazy.force after.(j) in
            List.for_all2 has_room (List.combine files sizes)
              (List.combine after adds)
          in
          List.for_all (( >= ) 0) adds
          || List.for_all is_open (List.init (i + 1) Fun.id)
        in
        let could i u =
          let is_read (v, cycle) = (not (comes_after u v)) || cycle <= clock in
          (not (List.exists (comes_after u) (List.take i block)))
          && (instructions u = 0 || List.for_all is_read ends)
        in
        let may i u = could i u && (i = 0 || fits every i u) in
        let lacks i u = could i u && not (fits grows i u) in
        let keeps_same u =
          match (ends, u) with
          | ([ last ], _) :: _, [ u ] ->
              let is_same (p, s) (p', s') = p = p' && s == s' in
              let is_kept k = List.exists (is_same k) (kept last) in
              List.exists is_kept (kept u)
          | _ -> false
        in
        let may = List.mapi may block in
        let same = List.map2 (fun may u -> may && keeps_same u) may block in
        let found =
          match List.find_index Fun.id same with
          | None -> List.find_index Fun.id may
          | found -> found
        in
        match found with
        | None ->
            if List.exists Fun.id (List.mapi lacks block) then refused ();
            go placed ends ~served (clock + 1) left
        | Some i ->
            let u = List.nth block i in
            let start, served =
              match u with
              | [ u ] when Ops.is Op.Call u && busy u > 0 ->
                  let start = Int.max clock served in
                  (start, start + busy u)
              | _ -> (clock, served)
            in
            let read_at =
              match u with
              | [ u ] when is_effect u -> clock
              | [ u ] when Ops.is Op.Call u && not (is_compare u) ->
                  start + latency u
              | [ _ ] ->
                  List.filter (fun (v, _) -> comes_after u v) ends
                  |> List.fold_left (fun n (_, cycle) -> Int.max n cycle) 0
              | _ -> clock + instructions u
            in
            go (u :: placed) ((u, read_at) :: ends) ~served
              (clock + instructions u)
              (List.filteri (fun j _ -> j <> i) left))
  in
  go [] [] ~served:0 0 all

(* The list within each of [room], and whether a line lacked registers there of
   a file to which the last gives more than the first. *)
let within ?(in_branch = ignore) ~workgroups isa lines =
  let few, all = room ~workgroups isa lines in
  let grows = List.map2 ( < ) few all in
  let list sizes =
    let lacked = ref false in
    let refused () = lacked := true in
    let rec body lines =
      let refused () =
        in_branch ();
        refused ()
      in
      one_order ~body ~sizes ~grows ~refused isa lines
    in
    let ordered = one_order ~body ~sizes ~grows ~refused isa lines in
    (sizes, ordered, !lacked)
  in
  List.map list [ few; all ]

(* The first list that lacks none, or the first of all. *)
let chosen lists =
  match List.find_opt (fun (_, _, lacked) -> not lacked) lists with
  | Some list -> list
  | None -> List.hd lists

let by_rule ~workgroups isa lines =
  let _, ordered, _ = chosen (within ~workgroups isa lines) in
  ordered

let by_wait =
  let lines = Testable.(list (make ~equal:( == ) ~pp:Ops.pp)) in
  let machine = { Toy.general = 3; vector = 32 } in
  let isa_of ?(machine = machine) { cycles; busy; _ } =
    let of_kind of_kinds ~default u =
      match Isa.code u with
      | Some name when name.[0] = 'm' ->
          List.nth of_kinds (Char.code name.[1] - Char.code '0')
      | _ -> default
    in
    let latency = of_kind cycles ~default:1
    and busy = of_kind busy ~default:0 in
    (* An instruction of the kinds keeps each source by its place. *)
    let kept u =
      match Isa.code u with
      | Some name when name.[0] = 'm' ->
          List.mapi (fun i s -> (i, s)) (Ops.src_without_body u)
      | _ -> []
    in
    let room _ ~workgroups ~threads:_ held =
      let groups = Int.max 1 (12 / List.fold_left Int.max 1 held) in
      List.map (Fun.const (12 / Int.min groups workgroups)) held
    in
    let pace = Some (Isa.Waits { latency; busy; kept; room }) in
    { (Toy.with_others few machine) with pace }
  in
  let count = ref 0 in
  let fresh () =
    incr count;
    Ops.int ~dtype:Int32 !count
  in
  let made name xs =
    Ops.ins ~regs:[ Isa.one_of (Toy.general machine) ] (fresh ()) name xs
  in
  let isa =
    isa_of
      {
        entries = [];
        cycles = [ 1; 9; 1; 1 ];
        busy = [ 0; 0; 0; 0 ];
        launch = 12;
      }
  in
  let ordered ?(workgroups = 1) =
    Linearizer.by_wait ~workgroups ~threads:1 isa
  in
  let line = Testable.make ~equal:( == ) ~pp:Ops.pp in
  group "by_wait"
    [
      test "a set that states no wait keeps the order" (fun () ->
          let before = list_of machine [ Made (3, []); Made (0, [ 0 ]) ] in
          equal lines before
            (Linearizer.by_wait ~workgroups:1 ~threads:1 (Toy.isa machine)
               before));
      (* Three registers: [first] takes the last of them, and [second] then
         frees [x]'s as it takes its own. *)
      test "a line comes up once it is the last to read a register" (fun () ->
          let x = made "m0" [] and slow = made "m1" [] in
          let waits = made "m0" [ slow ] in
          let first = made "m0" [ x ] and second = made "m0" [ x ] in
          let last = made "m0" [ waits; first; second ] in
          equal lines
            [ x; slow; first; second; waits; last ]
            (ordered [ x; slow; waits; first; second; last ]));
      (* [early] would find a register now, and none beside [waits], [a] and
         [b]. *)
      test "a line comes up only where each it passes has room" (fun () ->
          let slow = made "m1" [] in
          let waits = made "m0" [ slow ] in
          let a = made "m0" [ waits ] and b = made "m0" [ waits ] in
          let c = made "m0" [ waits ] in
          let sum = made "m0" [ a; b; c ] and early = made "m0" [] in
          let last = made "m0" [ sum; early ] in
          let before = [ slow; waits; a; b; c; sum; early; last ] in
          equal lines before (ordered before));
      test "a line comes up that takes what the one before it kept" (fun () ->
          let x = made "m0" [] and y = made "m0" [] in
          let first = made "m0" [ x ] and other = made "m0" [ y ] in
          let same = made "m0" [ x ] in
          let last = made "m0" [ first; other; same ] in
          equal lines
            [ x; y; first; same; other; last ]
            (ordered [ x; y; first; other; same; last ]));
      (* The list holds two registers, so that six groups run. The last of [x]'s
         readers takes the place of [x], and the others hold their values beside
         it. *)
      test "none does where fewer of the launch's groups would run" (fun () ->
          let x = made "m0" [] in
          let read () = made "m0" [ x ] in
          let a = read () and b = read () and c = read () in
          let store u = Ops.ins ~dtype:Void (fresh ()) "store" [ u ] in
          let to_a = store a and to_b = store b and to_c = store c in
          let before = [ x; a; to_a; b; to_b; c; to_c ] in
          let of_six = [ x; a; to_a; b; c; to_b; to_c ] in
          equal lines of_six (ordered ~workgroups:6 before);
          equal lines of_six (ordered ~workgroups:12 before);
          let of_four = [ x; a; b; c; to_a; to_b; to_c ] in
          equal lines of_four (ordered ~workgroups:4 before));
      (* The list holds two registers. [c] would come up beside [slow] and [b],
         and finds a third register where fewer groups run. A thread has no
         fourth for [e]. *)
      test "fewer groups run where all lines then have room" (fun () ->
          let slow = made "m1" [] in
          let a = made "m0" [ slow ] in
          let b = made "m0" [] and c = made "m0" [] and e = made "m0" [] in
          let of_two = made "m0" [ b; c ]
          and of_three = made "m0" [ b; c; e ] in
          let store u = Ops.ins ~dtype:Void (fresh ()) "store" [ u ] in
          let to_a = store a in
          let two = store of_two and three = store of_three in
          equal lines
            [ slow; b; c; of_two; a; to_a; two ]
            (ordered ~workgroups:12 [ slow; a; to_a; b; c; of_two; two ]);
          equal lines
            [ slow; b; c; a; to_a; e; of_three; three ]
            (ordered ~workgroups:12 [ slow; a; to_a; b; c; e; of_three; three ]));
      (* The list holds two registers and the one predicate. [c] finds a third
         register where fewer groups run, and [p'] finds no predicate in either
         list. *)
      test "fewer groups run though a line lacks what they don't give"
        (fun () ->
          let slow = made "m1" [] in
          let a = made "m0" [ slow ] in
          let predicate () =
            let regs = [ Isa.one_of (Toy.predicates few) ] in
            Ops.ins ~regs (fresh ()) "m0" []
          in
          let store xs = Ops.ins ~dtype:Void (fresh ()) "store" xs in
          let p = predicate () and p' = predicate () in
          let of_p = store [ p; a ] and of_p' = store [ p'; a ] in
          let b = made "m0" [] and c = made "m0" [] in
          let sum = made "m0" [ b; c ] in
          let of_sum = store [ sum ] in
          equal lines
            [ slow; p; b; c; sum; a; of_p; p'; of_p'; of_sum ]
            (ordered ~workgroups:12
               [ slow; a; p; of_p; p'; of_p'; b; c; sum; of_sum ]));
      prop "a register is held where a path reads it before it writes it" waits
        (fun w ->
          let isa = isa_of w in
          let lines = list_of machine w.entries in
          let rec carries = function
            | Loop (Get _ :: _) -> true
            | Loop entries -> List.exists carries entries
            | _ -> false
          in
          cover "a register that the next trip reads"
            (List.exists carries w.entries);
          cover "a register that a branch may write again"
            (List.exists (function Arm _ -> true | _ -> false) w.entries);
          equal (list int)
            (most_held isa (one_by_one lines))
            (Linearizer.most_held ~threads:1 isa lines));
      prop "the value named longest ago stays outside until it is read" waits
        (fun w ->
          let isa = isa_of w in
          let lines = list_of machine w.entries in
          let found, waits = reads_outside isa ~lines (one_by_one lines) in
          cover "a read finds its value outside" (found > 0);
          cover "a value stays outside though a register is free" waits;
          equal int found (Linearizer.reads_outside ~threads:1 isa ~lines lines));
      (* Two stores read [a] and [b], and two [c] and [d]. By need the four are
         held at once, and three registers hold them only where the second store
         of [a] and [b] comes before [c]. *)
      test "by need, past a file, what ends values comes early" (fun () ->
          let value () = made "m0" [] in
          let store xs = Ops.ins ~dtype:Void (fresh ()) "store" xs in
          let a = value () and b = value () in
          let c = value () and d = value () in
          let ab = store [ a; b ] and cd = store [ c; d ] in
          let ab' = store [ a; b ] and cd' = store [ c; d ] in
          let before = [ a; b; ab; c; d; cd; ab'; cd' ] in
          equal ~msg:"four registers" lines before
            (Linearizer.by_need ~threads:1 (with_registers 4 isa) before);
          equal ~msg:"three registers" lines
            [ a; b; ab; ab'; c; d; cd; cd' ]
            (Linearizer.by_need ~threads:1 isa before));
      test "by need, a value that only a branch writes is held too" (fun () ->
          let listed = ref [] in
          let rec line u =
            if not (List.memq u !listed) then begin
              List.iter line (Ops.src_without_body u);
              listed := u :: !listed
            end
          in
          let store xs = Ops.ins ~dtype:Void (fresh ()) "store" xs in
          (* The register that a branch by itself writes, after it. *)
          let branched k =
            let buf =
              Shape.placeholder ~slot:(-1 - k) ~addrspace:Reg [ 1 ] Dtype.Int32
            in
            let past = Ops.ins ~dtype:Void (fresh ()) "jge" [] in
            let r = Ops.range ~axis_type:Loop (Int 1) [ k ] in
            let r = Ops.replace r ~src:[ past ] in
            let x = made "m0" [ Ops.after (fresh ()) [ r ] ] in
            Ops.after buf [ Ops.end_ (Toy.set machine buf x) [ r ] ]
          in
          let b = branched 0 and d = branched 1 in
          let a = made "m0" [] and c = made "m0" [] in
          let ab = store [ a; b ] and cd = store [ c; d ] in
          let ab' = store [ a; b ] and cd' = store [ c; d ] in
          (* The branches may be skipped, so [b] and [d] are held from the
             start: with [a] and [c] that is four, in three registers. *)
          let last = [ a; ab; c; cd; ab'; cd' ] in
          List.iter line ([ b; d ] @ last);
          let after =
            Linearizer.by_need ~threads:1 isa (List.rev !listed)
            |> List.filter (fun u -> List.memq u last)
          in
          equal lines [ a; ab; ab'; c; cd; cd' ] after);
      prop "past a file, by need, another order may read fewer from outside"
        (Gen.with_pp pp_waits (Gen.one_of [ waits; crowded ]))
        (fun w ->
          let isa = isa_of w in
          let before = list_of machine w.entries in
          let need = Linearizer.by_need ~threads:1 roomy before in
          let after = Linearizer.by_need ~threads:1 isa before in
          let writers us =
            let compare (u, _) (v, _) = Ops.compare u v in
            List.sort compare (writers isa us)
          in
          cover "a buffer written twice in one block, in another order"
            (writes_again isa before && not (List.equal ( == ) need after));
          equal
            (list (pair line (list (option line))))
            (writers need) (writers after);
          (* What one block leaves outside, the next may have to read. *)
          let found us =
            fst (reads_outside isa ~lines:before (rows ~body:Fun.id us))
          in
          let is_block =
            List.for_all
              (fun u -> Ops.op u = Op.Sink || not (is_bound u))
              before
          in
          cover "fewer in one block" (is_block && found after < found need);
          if is_block then
            let early = ended_first isa need in
            equal lines (if found early < found need then early else need) after);
      prop "lines come up by the rule it states" ~count:100 waits_and_sums
        (fun w ->
          (* With a register more than [machine], lists that hold three gain one
             where fewer groups run. *)
          let machine = { machine with general = 4 } in
          let isa = isa_of ~machine w in
          let before = list_of machine w.entries in
          let workgroups = w.launch in
          let after = Linearizer.by_wait ~workgroups ~threads:1 isa before in
          let has is_entry = List.exists is_entry w.entries in
          cover "a line comes up" (not (List.equal ( == ) before after));
          cover "a loop" (has (function Loop _ -> true | _ -> false));
          cover "a compare" (has (function Pick _ -> true | _ -> false));
          cover "a branch that gives a value"
            (has (function Arm _ -> true | _ -> false));
          cover "a value of two registers"
            (has (function Pair _ -> true | _ -> false));
          let own lines =
            List.filter
              (fun row -> List.length row > 1)
              (rows ~body:Fun.id lines)
          in
          cover "a line that comes up in a branch"
            (not (List.equal (List.equal ( == )) (own before) (own after)));
          let roomy =
            let file (f : Isa.file) =
              {
                f with
                registers = List.concat (List.init 9 (Fun.const f.registers));
              }
            in
            { isa with files = (fun n -> List.map file (isa.files n)) }
          in
          cover "a line that a file has no room for"
            (not (List.equal ( == ) after (by_rule ~workgroups roomy before)));
          let without_kept =
            match isa.pace with
            | Some (Waits w) ->
                { isa with pace = Some (Waits { w with kept = Fun.const [] }) }
            | _ -> isa
          in
          cover "a line that takes what the one before it kept"
            (not
               (List.equal ( == ) after
                  (by_rule ~workgroups without_kept before)));
          cover "a launch too small for the groups that the list lets run"
            (room ~workgroups isa before <> room ~workgroups:12 isa before);
          let lacks_in_branch = ref false in
          let in_branch () = lacks_in_branch := true in
          let lists = within ~in_branch ~workgroups isa before in
          let lacking = List.map (fun (_, _, lacked) -> lacked) lists in
          cover "a list that has room where fewer groups run"
            (lacking = [ true; false ]);
          cover "a list that lacks room there too" (lacking = [ true; true ]);
          cover "a line of a branch that lacks room" !lacks_in_branch;
          let sizes, expected, _ = chosen lists in
          List.iter2
            (fun than held -> at_most ~msg:"held at most" int ~than held)
            sizes
            (most_held isa (rows ~body:Fun.id after));
          equal lines expected after);
    ]

(* Kernels of a workgroup of two, for what their lists store: what each entry
   adds, reading values by their place among those before it. *)
type work =
  | Sum of int * int
  | Product of int * int
  | Least of int * int
  | Rare of int * int (* a product where the first is less, by a branch *)
  | Put of int * int (* a value in one of the thread's shared cells *)
  | Fetch of bool * int (* one of its own shared cells, or of the other's *)
  | Keep of int

let pp_work ppf = function
  | Sum (a, b) -> Format.fprintf ppf "sum %d %d" a b
  | Product (a, b) -> Format.fprintf ppf "product %d %d" a b
  | Least (a, b) -> Format.fprintf ppf "least %d %d" a b
  | Rare (a, b) -> Format.fprintf ppf "rare %d %d" a b
  | Put (k, a) -> Format.fprintf ppf "put %d %d" k a
  | Fetch (own, k) ->
      Format.fprintf ppf "fetch %d of %s" k (if own then "its own" else "other")
  | Keep a -> Format.fprintf ppf "keep %d" a

let shared_cells = 2

let work =
  let open Gen in
  let two = pair (int_range 0 9) (int_range 0 9) in
  let entry =
    frequency
      [
        (3, map (fun (a, b) -> Sum (a, b)) two);
        (3, map (fun (a, b) -> Product (a, b)) two);
        (2, map (fun (a, b) -> Least (a, b)) two);
        (1, map (fun (a, b) -> Rare (a, b)) two);
        ( 3,
          map
            (fun (k, a) -> Put (k, a))
            (pair (int_range 0 (shared_cells - 1)) (int_range 0 9)) );
        ( 3,
          map
            (fun (own, k) -> Fetch (own, k))
            (pair bool (int_range 0 (shared_cells - 1))) );
        (2, map (fun a -> Keep a) (int_range 0 9));
      ]
  in
  with_pp
    Format.(pp_print_list ~pp_sep:pp_print_space pp_work)
    (list ~size:(int_range 4 24) entry)

let threads = 2
let given = 4

(* The kernel of [entries], and how many of its barriers have a load before them
   of what a store after them writes. A barrier parts shared cells written from
   those read, and names the stores before it alone. *)
let kernel_of entries =
  let i32 n = Ops.int ~dtype:Int32 n in
  let count = List.length entries + 1 in
  let thread = Ops.range ~axis_type:Local ~dtype:Int32 (Int threads) [ 0 ] in
  let arg slot n = Shape.param ~shape:[ Int (threads * n) ] slot Dtype.Int32 in
  let own n k = Ops.O.((thread * i32 n) + i32 k) in
  let others n k = Ops.O.(((i32 1 - thread) * i32 n) + i32 k) in
  let at b i = Ops.index b [ i ] in
  let shared =
    Shape.placeholder ~slot:1 ~addrspace:Local
      [ threads * shared_cells ]
      Dtype.Int32
  in
  let ids = ref 1 in
  let next () =
    incr ids;
    !ids
  in
  let kept = ref [] and values = ref [] in
  (* The barrier before the shared accesses now made, and since it the stores,
     the cells written and those read of the other thread. *)
  let barrier = ref None and stores = ref [] in
  let written = ref [] and read = ref [] in
  let crossed = ref 0 in
  let part () =
    if !read <> [] then incr crossed;
    barrier := Some (Ops.barrier (Option.to_list !barrier @ !stores));
    stores := [];
    written := [];
    read := []
  in
  let cells () = Ops.after shared (Option.to_list !barrier) in
  let put k x =
    if List.mem k !written || List.mem k !read then part ();
    written := k :: !written;
    stores := Ops.store (at (cells ()) (own shared_cells k)) x :: !stores
  in
  let keep x =
    let n = List.length !kept in
    kept := Ops.store (at (arg 0 count) (own count n)) x :: !kept
  in
  let pick k = List.nth !values (k mod List.length !values) in
  let add x = values := x :: !values in
  let rare a b =
    let register =
      Shape.placeholder ~slot:(next ()) ~addrspace:Reg [ 1 ] Dtype.Int32
    in
    let first = Ops.store (at register (i32 0)) a in
    let trips = Ops.where Ops.O.(a < b) (i32 1) (i32 0) in
    let r = Ops.range ~dtype:Int32 (Sym trips) [ next () ] in
    let last =
      Ops.store (at (Ops.after register [ first; r ]) (i32 0)) Ops.O.(a * b)
    in
    let left = Ops.after register [ Ops.end_ last [ r ] ] in
    Ops.load (at left (i32 0)) []
  in
  let run = function
    | Sum (a, b) -> add Ops.O.(pick a + pick b)
    | Product (a, b) -> add Ops.O.(pick a * pick b)
    | Least (a, b) ->
        let a = pick a and b = pick b in
        add (Ops.where Ops.O.(a < b) a b)
    | Rare (a, b) -> add (rare (pick a) (pick b))
    | Put (k, a) -> put k (pick a)
    | Fetch (is_own, k) ->
        if List.mem k !written then part ();
        if not is_own then read := k :: !read;
        let place = (if is_own then own else others) shared_cells k in
        add (Ops.load (at (cells ()) place) [])
    | Keep a -> keep (pick a)
  in
  List.iter
    (fun k -> add (Ops.load (at (arg 1 given) (own given k)) []))
    (List.init given Fun.id);
  List.iter (fun k -> put k (pick k)) (List.init shared_cells Fun.id);
  List.iter run entries;
  keep (List.hd !values);
  let effects = Ops.group (!kept @ !stores @ Option.to_list !barrier) in
  let sink =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"k" ~opts_to_apply:[] ())
      [ Ops.end_ effects [ thread ] ]
  in
  (sink, !crossed)

let input thread k = (thread * given) + k + 2

(* What the kernel of [entries] stores by its definition, by thread and in
   order: each entry is run by one thread and then the other. *)
let stored_by entries =
  let wrap n = Int32.to_int (Int32.of_int n) in
  let all f = Array.init threads f in
  let pick values k = List.nth values (k mod List.length values) in
  let start t = List.rev (List.init given (input t)) in
  let values = all start and kept = all (Fun.const []) in
  let shared = all (fun t -> Array.init shared_cells (pick values.(t))) in
  let each f = Array.iteri f (Array.copy values) in
  let compute f = each (fun t vs -> values.(t) <- wrap (f t vs) :: vs) in
  let binary f a b = compute (fun _ vs -> f (pick vs a) (pick vs b)) in
  let run = function
    | Sum (a, b) -> binary ( + ) a b
    | Product (a, b) -> binary ( * ) a b
    | Least (a, b) -> binary Int.min a b
    | Rare (a, b) -> binary (fun x y -> if x < y then x * y else x) a b
    | Put (k, a) -> each (fun t vs -> shared.(t).(k) <- pick vs a)
    | Fetch (is_own, k) ->
        compute (fun t _ -> shared.(if is_own then t else 1 - t).(k))
    | Keep a -> each (fun t vs -> kept.(t) <- pick vs a :: kept.(t))
  in
  List.iter run entries;
  run (Keep 0);
  let row t = List.mapi (fun n x -> ((t, n), x)) (List.rev kept.(t)) in
  List.concat_map row (List.init threads Fun.id)

let workgroup =
  (* A product takes longer than a sum, and a load than either. *)
  let latency u =
    match Isa.code u with Some "ld" -> 40 | Some "MUL" -> 7 | _ -> 1
  in
  let toy pace =
    let wrap isa =
      Allocation.checked ~sets_flags:Toy.sets_flags { isa with Isa.pace }
    in
    Toy.renderer ~wrap { general = 12; vector = 4 }
  in
  let of_place k : Dtype.value =
    `Int (Bigint.of_int (input (k / given) (k mod given)))
  in
  let inputs = [ (1, Array.init (threads * given) of_place) ] in
  group "a workgroup's kernel"
    [
      test "reads a buffer before the barrier that a store of it follows"
        (fun () ->
          let i32 n = Ops.int ~dtype:Int32 n in
          let thread = Ops.range ~axis_type:Local ~dtype:Int32 (Int 2) [ 0 ] in
          let other = Ops.O.(i32 1 - thread) in
          let shared slot =
            Shape.placeholder ~slot ~addrspace:Local [ 2 ] Dtype.Int32
          in
          let element ?(after = []) buf i =
            Ops.index (Ops.after buf after) [ i ]
          in
          (* Of the two buffers staged, the one read after the second barrier
             has the lower slot. *)
          let kept = shared 1 and replaced = shared 2 in
          let stage buf = Ops.store (element buf thread) thread in
          let staged = Ops.barrier [ stage kept; stage replaced ] in
          let read = Ops.load (element ~after:[ staged ] replaced other) [] in
          let after = [ Ops.barrier [ staged ] ] in
          let replace = Ops.store (element ~after replaced thread) (i32 7) in
          let late = Ops.load (element ~after kept other) [] in
          let out k x =
            let into = Shape.param ~shape:[ Int 4 ] 0 Dtype.Int32 in
            Ops.store (element into Ops.O.((thread * i32 2) + i32 k)) x
          in
          let effects = Ops.group [ out 0 late; out 1 read; replace ] in
          let sink = Ops.sink [ Ops.end_ effects [ thread ] ] in
          let lines = Linearizer.linearize (Order.loads_first sink) in
          let is_load u =
            Ops.is Op.Load u && Ops.buf_uop (Ops.nth u 0) == replaced
          in
          let place is_line = Option.get (List.find_index is_line lines) in
          let barriers = List.filter (Ops.is Op.Barrier) lines in
          less int ~than:(place (( == ) (List.nth barriers 1))) (place is_load));
      cases ~id:fst
        "ends a trip once its condition read what the next one writes"
        [ ("no barrier", Fun.id); ("a barrier", fun u -> Ops.barrier [ u ]) ]
        (fun (_, ends) ->
          let i32 n = Ops.int ~dtype:Int32 n and zero = Ops.int 0 in
          let thread = Ops.range ~axis_type:Local ~dtype:Int32 (Int 2) [ 0 ] in
          let at buf i = Ops.index buf [ i ] in
          let count = Shape.placeholder ~slot:1 ~addrspace:Reg [ 1 ] Int32 in
          let shared = Shape.placeholder ~slot:2 ~addrspace:Local [ 2 ] Int32 in
          let start = Ops.after count [ Ops.store (at count zero) (i32 0) ] in
          let loop = Ops.loop 1 in
          let next = Ops.O.(at (Ops.after start [ loop ]) zero + i32 1) in
          (* Each thread shares its trips, and both stop at the first's
             third. *)
          let trip =
            Ops.group
              [
                Ops.store (at start zero) next;
                Ops.store (at (Ops.after shared [ loop ]) thread) next;
              ]
          in
          let first = at (Ops.after shared [ trip ]) zero in
          let trips =
            Ops.backedge (ends trip) ~loop
              ~cond:Ops.O.(Ops.load first [] < i32 3)
          in
          let out = Shape.param ~shape:[ Int 2 ] 0 Dtype.Int32 in
          let store =
            Ops.store (at out thread) (at (Ops.after start [ trips ]) zero)
          in
          let sink =
            Ops.sink
              ~kernel:(Ops.kernel_info ~name:"k" ~opts_to_apply:[] ())
              [ Ops.end_ store [ thread ] ]
          in
          let lines = Ops.src (Ops.nth (Codegen.linearize sink (toy None)) 1) in
          let stored (s : Toy.store) =
            match s.value with
            | `Int z -> (s.element, Bigint.to_int z)
            | _ -> (s.element, 0)
          in
          equal
            (list (pair int int))
            [ (0, 3); (1, 3) ]
            (List.sort compare
               (List.map stored (Toy.run ~threads:2 ~inputs:[] lines))));
      prop "stores what it says" ~count:200 work (fun entries ->
          let sink, crossed = kernel_of entries in
          let listed pace =
            Ops.src (Ops.nth (Codegen.linearize sink (toy pace)) 1)
          in
          let by_need = listed None
          and by_wait =
            let kept = Fun.const [] in
            let room _ ~workgroups:_ ~threads:_ =
              List.map (Fun.const max_int)
            in
            let busy = Fun.const 0 in
            listed (Some (Waits { latency; busy; kept; room }))
          in
          let count = List.length entries + 1 in
          let of_store (s : Toy.store) =
            let value =
              match s.value with `Int z -> Bigint.to_int z | _ -> 0
            in
            ((s.element / count, s.element mod count), value)
          in
          let has is_entry = List.exists is_entry entries in
          cover "a branch that gives a value"
            (has (function Rare _ -> true | _ -> false));
          cover "a compare" (has (function Least _ -> true | _ -> false));
          cover "a load before a barrier that does not name it" (crossed > 0);
          let codes = List.map Isa.code in
          cover "a line that comes up" (codes by_need <> codes by_wait);
          let stores msg lines =
            equal ~msg
              (list (pair (pair int int) int))
              (stored_by entries)
              (List.sort compare
                 (List.map of_store (Toy.run ~threads ~inputs lines)))
          in
          stores "no latency" by_need;
          stores "a latency" by_wait);
    ]

let () =
  exit
    (run "Tolk.Linearizer"
       [
         loops;
         linearize;
         read_only_by;
         by_need;
         by_wait;
         workgroup;
         branches;
         add_control_flow;
         pm_split_ends;
       ])
