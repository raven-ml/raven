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

let chain sink =
  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point
    ~ctx:(Linearizer.cfg_context sink)
    sink (Before_sources Linearizer.pm_add_control_flow)

(* A linearization is written as the sources of a [LINEAR], a program in
   execution order. *)
let linear sink = Ops.v Op.Linear ~src:(Linearizer.linearize sink)
let toposorted f = Setting.context [ B (Setting.tuple_order, false) ] f

(* The cases of an input golden are its sink's sources, in order. *)
let case file cell =
  List.nth (Ops.src (Golden.sink file)) (int_of_string (cell "src"))

(* Kernels recorded by gen/codegen/late/linearizer.py, with the passes their
   goldens record besides linearization: [`Split] for pm_split_ends, [`Chain]
   for pm_add_control_flow. The CPU kernels are compiled for Clang; [sum_group]
   and [matmul_local] for CUDA, with workgroup memory and barriers;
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
  Golden.graph (golden name "_linear") (fun () -> linear (sink name ""))

let split_kernel name =
  Golden.graph (golden name "_split") (fun () -> split (sink name "_unsplit"))

let chained_kernel name =
  Golden.graph (golden name "_chained") (fun () ->
      chain (sink name "_unchained"))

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

let compiled sink = Linearizer.linearize (chain (to_special (split sink)))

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

let ops lines =
  List.map (fun (i, u) -> (i, Format.asprintf "%a" Op.pp (Ops.op u))) lines

(* The position and operation that begin each printed line. *)
let printed_ops text =
  String.split_on_char '\n' text
  |> List.filter (fun l -> String.trim l <> "")
  |> List.map (fun l ->
      match String.split_on_char ' ' l |> List.filter (( <> ) "") with
      | i :: op :: _ -> (int_of_string i, op)
      | _ -> failf "%S names no position and operation" l)

let printing setting k =
  ignore (output ());
  let order =
    Setting.context
      [ B (Setting.debug_linearize, setting); B (Setting.no_color, true) ]
      (fun () -> Linearizer.linearize k)
  in
  flush stdout;
  (order, output ())

let linearize =
  group "linearize"
    [
      prop "is a topological order of the sink's nodes, the sink last"
        ~examples:linearize_inputs kernels_gen (fun k ->
          is_topological k (Linearizer.linearize k));
      prop "without the structural tie-break, is a topological order"
        ~examples:linearize_inputs kernels_gen (fun k ->
          toposorted (fun () -> is_topological k (Linearizer.linearize k)));
      group "orders each kernel as its golden states"
        (Golden.cases "orders.golden" (fun cell ->
             equal Uops.uop
               (case "orders_output.golden" cell)
               (linear (case "orders_input.golden" cell)))
        :: List.map (fun (name, _) -> linearized name) kernels);
      group
        "without the structural tie-break, orders each kernel as its golden \
         states"
        [
          Golden.graph "matmul_linear_toposort.golden" (fun () ->
              toposorted (fun () -> linear (sink "matmul" "")));
          Golden.graph "conv_linear_toposort.golden" (fun () ->
              toposorted (fun () -> linear (sink "conv" "")));
          Golden.graph "orders_output_toposort.golden" (fun () ->
              let cases = Ops.src (Golden.sink "orders_input.golden") in
              toposorted (fun () -> Ops.sink (List.map linear cases)));
        ];
      test "under debug_linearize, prints each node's position and operation"
        (fun () ->
          let order, text = printing true (sink "dependent_loop_bound" "") in
          equal
            (list (pair int string))
            (ops (List.mapi (fun i u -> (i, u)) order))
            (printed_ops text));
      test "without debug_linearize, prints nothing" (fun () ->
          let _, text = printing false (sink "dependent_loop_bound" "") in
          equal string "" text);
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

let pm_add_control_flow =
  group "pm_add_control_flow"
    [
      group "chains each kernel's loops as its golden states"
        (Golden.cases "chains.golden" (fun cell ->
             equal Uops.uop
               (case "chains_output.golden" cell)
               (chain (case "chains_input.golden" cell)))
        :: List.map chained_kernel (recorded `Chain));
      test "a range that would run after a loop depending on it is rejected"
        (fun () ->
          rejects (fun () ->
              Linearizer.cfg_context (Golden.sink "cyclic.golden")));
    ]

let () =
  exit
    (run "Tolk.Linearizer"
       [ loops; linearize; pm_add_control_flow; pm_split_ends ])
