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

(* Which nodes of a kernel run in the range [r]: those that depend on it, and
   those that others alone which do read. *)
let runs_in nodes r =
  let readers = Linearizer.readers nodes and found = Ops.Tbl.create 64 in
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
          let lines =
            Linearizer.by_need ~registers:16 (Linearizer.linearize k)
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
              Linearizer.by_need ~registers:16 (around 0 [ x ] x @ read)));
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

let by_need =
  let seed = Ops.ins (Ops.int ~dtype:Int32 0) "imm" [] in
  (* every leaf another instruction, with one line that no line of it reads *)
  let lines_of t =
    let count = ref 0 and lines = ref [] in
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
      cases "chains run one after another where they are short or many"
        ~id:(fun (count, length) -> Format.asprintf "%d of %d" count length)
        [ (2, 250); (200, 5) ]
        (fun (count, length) ->
          let after = Linearizer.by_need ~registers:16 (chains count length) in
          equal int 1 (held after));
      test "lines that are no instruction do not make a block long" (fun () ->
          let constants = List.init 100 (fun k -> Ops.int (1000 + k)) in
          let before = constants @ chains 2 250 in
          equal int 1 (held (Linearizer.by_need ~registers:16 before)));
      cases "chains of a long block stay together"
        ~id:(fun (count, _, registers) ->
          Format.asprintf "%d with %d registers" count registers)
        [ (2, 260, 16); (200, 5, 32) ]
        (fun (count, length, registers) ->
          let before = chains count length in
          equal lines before (Linearizer.by_need ~registers before));
      prop "a tree holds the fewest values at once" ~count:200 tree (fun t ->
          let before, _ = lines_of t in
          cover "an operand that needs more than the one before it"
            (held before > fewest t);
          equal int (fewest t) (held (Linearizer.by_need ~registers:16 before)));
      cases "each line stays between the same bounds, after its sources"
        ~id:Fun.id (recorded `Chain) (fun name ->
          let before = Linearizer.linearize (sink name "_chained") in
          let after = Linearizer.by_need ~registers:16 before in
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
            Linearizer.by_need ~registers:16 [ seed; register; next; store ]
          in
          equal lines [ register ] (List.take 1 after));
    ]

let () =
  exit
    (run "Tolk.Linearizer"
       [ loops; linearize; by_need; branches; add_control_flow; pm_split_ends ])
