open Windtrap
open Tolk

let uir root = Uir.render ~color:false root

(* tinygrad prints the text, ended. *)
let ended s = s ^ "\n"

(* The sources of a graph golden's sink, read once. *)
let args = lazy (Ops.src (Golden.sink "args.golden"))
let roots = lazy (Ops.src (Golden.sink "roots.golden"))

(* Lines separated by newlines, the last not ended: an empty text has none. *)
let lines = function "" -> [] | s -> String.split_on_char '\n' s

(* A constant, or a stack of constants such as a variable's empty stack of
   bounds, has no line. *)
let has_line u =
  match Ops.op u with
  | Op.Const -> false
  | Op.Stack -> not (List.for_all (fun s -> Ops.op s = Op.Const) (Ops.src u))
  | _ -> true

let a = Ops.variable "a" (`Int (Bigint.of_int 1)) (`Int (Bigint.of_int 5))

let goldens =
  group "writes each graph as its golden states"
    [
      Golden.text "program_uir.golden" (fun () ->
          ended (uir (Golden.sink "program.golden")));
      Golden.text "program_uir_colored.golden" (fun () ->
          Setting.context
            [ B (Setting.no_color, false) ]
            (fun () -> ended (Uir.render (Golden.sink "program.golden"))));
      Golden.text "args_uir.golden" (fun () ->
          ended (uir (Golden.sink "args.golden")));
      Golden.text "store_kernel_uir.golden" (fun () ->
          ended (uir (Golden.sink "store_kernel.golden")));
      Golden.text "symbolic_vars_uir.golden" (fun () ->
          ended (uir (Golden.sink "symbolic_vars.golden")));
      Golden.text "roots_uir.golden" (fun () ->
          String.concat "\n"
            (List.map (fun r -> ended (uir r)) (Lazy.force roots)));
    ]

(* Graphs: the golden sources, which hold every form of argument and of root,
   and random expressions, whose nodes are read at different depths. *)
let examples = lazy (Lazy.force args @ Lazy.force roots)
let graph = Gen.with_pp Ops.pp (Gen.map Expressions.node Expressions.scenario)

let shared nodes =
  let srcs = List.concat_map Ops.src nodes in
  List.exists
    (fun u -> has_line u && List.length (List.filter (( == ) u) srcs) > 1)
    nodes

let in_argument u =
  match Ops.arg u with Ops.Program p -> p.params <> [] | _ -> false

(* Each line is [%i = op], [i] counting from 0, for each node with a line in
   order, and a root without one ends the text with a line of its own. *)
let line_per_node root =
  let nodes = List.filter has_line (Ops.toposort ~calls:Enter root) in
  cover "a root without a line" (not (has_line root));
  cover "a node read twice" (shared nodes);
  cover "a node in an argument" (List.exists in_argument nodes);
  let written = lines (uir root) in
  let own = if has_line root then 0 else 1 in
  equal int (List.length nodes + own) (List.length written);
  let numbered = List.filteri (fun i _ -> i < List.length nodes) written in
  List.iteri
    (fun i (u, line) ->
      starts_with
        ~prefix:
          (Printf.sprintf "%%%d = %s" i
             (String.lowercase_ascii (Op.name (Ops.op u))))
        line)
    (List.combine nodes numbered)

(* tolk's own fields, which tinygrad's records lack, as the graph codec writes
   them: each only where it differs from its default. *)
let last_line u = List.nth (List.rev (lines (uir u))) 0
let body = Ops.v Op.Sink

let stage keep =
  Ops.Stage { device = Some "CPU"; addrspace = Dtype.Global; keep }

let fields =
  cases "writes tolk's own fields where they differ from their defaults"
    ~id:(fun (id, _, _) -> id)
    [
      ( "storage",
        Ops.v Op.Param ~arg:(Param (Ops.param_arg ~slot:0 Dtype.Float32)),
        "%0 = param slot=0 dtype=f32" );
      ( "storage at a phase and an alignment",
        Ops.v Op.Param
          ~arg:(Param (Ops.param_arg ~phase:4 ~align:8 ~slot:0 Dtype.Float32)),
        "%0 = param slot=0 dtype=f32 phase=4 align=8" );
      ( "a split kernel",
        Ops.v Op.Sink
          ~arg:
            (Kernel
               (Ops.kernel_info
                  ~split:{ iterations = Int 8; lo = 0; hi = 1 }
                  ())),
        "%0 = sink name=test split=[8 0 1]" );
      ( "a row kernel",
        Ops.v Op.Sink ~arg:(Kernel (Ops.kernel_info ~row:true ())),
        "%0 = sink name=test row=true" );
      ( "a call",
        Ops.v Op.Call ~src:[ body ]
          ~arg:
            (Call
               {
                 precompile = false;
                 inline = false;
                 makes = [];
                 frees = [];
                 write = [];
               }),
        "%1 = call %0" );
      ( "a call told its storage, of disjoint writes",
        Ops.v Op.Call ~src:[ body ]
          ~arg:
            (Call
               {
                 precompile = false;
                 inline = false;
                 makes = [ 0 ];
                 frees = [ 1; 2 ];
                 write = [ (0, 1); (2, 3) ];
               }),
        "%1 = call %0 makes=[0] frees=[1 2] write=[[0 1] [2 3]]" );
      ( "a removable stage",
        Ops.v Op.Stage ~src:[ Ops.float 1.5 ] ~arg:(stage Removable),
        "%0 = stage 1.5 device=CPU removable=true" );
      ( "a broadcast stage",
        Ops.v Op.Stage ~src:[ Ops.float 1.5 ] ~arg:(stage Broadcast),
        "%0 = stage 1.5 device=CPU removable=true broadcast=true" );
      ( "a whole stage",
        Ops.v Op.Stage ~src:[ Ops.float 1.5 ] ~arg:(stage Whole),
        "%0 = stage 1.5 device=CPU" );
    ]
    (fun (_, u, line) -> equal string line (last_line u))

let render =
  group "render"
    [
      goldens;
      test "writes a constant in its user" (fun () ->
          let x = Ops.add (Ops.float 1.5) (Ops.float (-0.)) in
          equal string "%0 = add 1.5 -0.0" (uir x));
      prop
        "writes a line per node that is no constant nor stack of constants, \
         numbered from 0, and one for a root without one"
        ~examples:(Lazy.force examples) graph line_per_node;
      prop "writes a root with a line as render_nodes writes its graph"
        ~examples:(Lazy.force examples) graph (fun r ->
          assume (has_line r);
          equal string
            (Uir.render_nodes ~color:false (Ops.toposort ~calls:Enter r))
            (uir r));
      fields;
      test "writes without colour without color, whatever no_color" (fun () ->
          let sink = Golden.sink "program.golden" in
          let under no_color =
            Setting.context
              [ B (Setting.no_color, no_color) ]
              (fun () -> uir sink)
          in
          equal string (under true) (under false));
    ]

let render_nodes =
  group "render_nodes"
    [
      test "writes nothing for no node" (fun () ->
          equal string "" (Uir.render_nodes []));
      test
        "raises Not_found on a source with a line that is not among the nodes"
        (fun () ->
          raises Not_found (fun () ->
              Uir.render_nodes ~color:false [ Ops.add a (Ops.int 1) ]));
    ]

let () = exit (run "Tolk.Uir" [ render; render_nodes ])
