(* What a kernel's loops write once their stores run in vectors. *)

open Windtrap
open Tolk

(* A host for each width of register, with the bytes it holds. *)
let hosts =
  let host make renderer arch =
    make { Helpers.Target.empty with device = "CPU"; renderer; arch }
  in
  [
    (16, host Arm64.renderer "ARM64" "arm64,generic");
    (32, host X86.renderer "X86" "x86_64,x86-64-v3");
    (64, host Riscv64.renderer "RISCV64" "riscv64,rv64gc,v,zvl512b");
  ]

(* Kernels

   [rows] rows of [trips] cells, with a guard cell before each and two after. A
   trip stores into one or two of them, over what the buffers hold. *)

(* The cell [off] from the trip's own or, if [fixed], from the first row's first
   one at every trip. *)
type cell = { slot : int; off : int; fixed : bool }

(* A [gated] store is one of the first half of the trips. *)
type stored = { over : cell; terms : cell list; adds : int; gated : bool }

type kernel = {
  types : Dtype.t list; (* Of each slot. *)
  rows : int option;
  trips : int;
  axis : Ops.Axis_type.t; (* Of the loop over a row. *)
  row_inside : bool; (* The rows' range is the inner one of the end's. *)
  apart : bool; (* Each range has an end of its own. *)
  beside : bool; (* A store to memory runs in no loop, so no loop is split. *)
  stores : stored list;
}

let slots = 4
let cells k = Option.value k.rows ~default:1 * (k.trips + 3)

let sink_of k =
  let row = if k.row_inside then 2 else 0 in
  let i =
    Option.map (fun n -> Ops.range ~axis_type:Weak (Int n) [ row ]) k.rows
  in
  let j = Ops.range ~axis_type:k.axis (Int k.trips) [ 1 ] in
  let width = Ops.int (k.trips + 3) in
  let at { slot; off; fixed } =
    let first = Ops.add j (Ops.int (1 + off)) in
    let row i = Ops.O.((i * width) + first) in
    let place =
      if fixed then Ops.int (1 + off) else Option.fold i ~none:first ~some:row
    in
    let shape = [ Ops.Int (cells k) ] in
    Ops.index (Shape.param ~shape slot (List.nth k.types slot)) [ place ]
  in
  let store { over; terms; adds; gated } =
    let at_over = at over in
    let dt = Ops.dtype at_over in
    let start =
      Shape.const_like at_over
        (Dtype.truncate dt (`Int (Bigint.of_int adds)) :> Dtype.const)
    in
    let add acc r = Ops.add acc (Ops.cast (at r) dt) in
    let half = Ops.int (k.trips / 2) in
    let gate = if gated then Some Ops.O.(j < half) else None in
    Ops.store ?gate at_over (List.fold_left add start terms)
  in
  let body = Ops.group (List.map store k.stores) in
  let ended =
    match i with
    | None -> Ops.end_ body [ j ]
    | Some i when k.apart ->
        let inner, outer = if k.row_inside then (i, j) else (j, i) in
        Ops.end_ (Ops.end_ body [ inner ]) [ outer ]
    | Some i -> Ops.end_ body [ j; i ]
  in
  let alone =
    let at = Ops.index (Shape.param ~shape:[ Ops.Int 1 ] slots Int32) in
    Ops.store (at [ Ops.int 0 ]) (Ops.int ~dtype:Int32 1)
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"stores" ())
    (if k.beside then [ ended; alone ] else [ ended ])

(* A trip's stores and loads have no order among themselves, so none may touch
   the cell another stores. *)
let is_ordered k =
  let clear a b =
    let meets t = t = a.over || (t.fixed && t.slot = a.over.slot) in
    not (List.exists meets (b.over :: b.terms))
  in
  match k.stores with [ a; b ] -> clear a b && clear b a | _ -> true

(* A kernel's types are all integers or all floats: a sum over many trips can
   pass what a float converts to an integer from. *)
let families = Dtype.[ [ Uint8; Int16; Int32; Int64 ]; [ Float32; Float64 ] ]

let kernel =
  let open Gen in
  let read =
    let+ slot = int_range 0 (slots - 1)
    and+ off = int_range (-1) 1
    and+ fixed = frequency [ (7, constant false); (1, constant true) ] in
    { slot; off; fixed }
  in
  let over =
    let+ slot = int_range 0 1 and+ off = int_range (-1) 1 in
    { slot; off; fixed = false }
  in
  let stored =
    let+ over = over
    and+ own = of_list [ []; [ false ]; [ false; true ] ]
    and+ others = list ~size:(int_range 0 2) read
    and+ adds = int_range 0 5
    and+ gated = frequency [ (9, constant false); (1, constant true) ] in
    let terms = List.map (fun fixed -> { over with fixed }) own @ others in
    { over; terms; adds; gated }
  in
  let* family = of_list families in
  let* types = list ~size:(constant slots) (of_list family) in
  let+ rows = option (int_range 1 3)
  and+ trips =
    frequency
      [ (1, int_range 0 9); (1, of_list [ 15; 16; 17; 31; 33; 65; 129 ]) ]
  and+ axis = of_list Ops.Axis_type.[ Weak; Loop ]
  and+ row_inside = frequency [ (3, constant false); (1, constant true) ]
  and+ apart = bool
  and+ beside = bool
  and+ stores = list ~size:(int_range 1 2) stored in
  { types; rows; trips; axis; row_inside; apart; beside; stores }

let pp ppf k =
  let read ppf { slot; off; fixed } =
    Format.fprintf ppf "%a%d[%s%+d]" Dtype.pp (List.nth k.types slot) slot
      (if fixed then "" else "j")
      off
  in
  let store { over; terms; adds; gated } =
    Format.fprintf ppf "@ %a = %d" read over adds;
    List.iter (Format.fprintf ppf " + %a" read) terms;
    if gated then Format.fprintf ppf " if j < %d" (k.trips / 2)
  in
  Format.fprintf ppf "%d %s trips, %s" k.trips
    (match k.axis with Weak -> "weak" | _ -> "serial")
    (match k.rows with
    | None -> "alone"
    | Some n ->
        Printf.sprintf "%s %d rows, %s"
          (if k.row_inside then "around" else "in")
          n
          (if k.apart then "an end each" else "in one end"));
  if k.beside then Format.fprintf ppf ", beside a store";
  List.iter store k.stores

(* The law *)

(* Neighbours differ, so that a cell read or written out of turn shows. *)
let filled k =
  let cell slot dt c =
    Dtype.truncate dt (`Int (Bigint.of_int (((slot * 61) + c) mod 251)))
  in
  let buffer slot dt = (slot, Array.init (cells k) (cell slot dt)) in
  (slots, [| `Int Bigint.zero |]) :: List.mapi buffer k.types

let contents = list (pair int (array Dtypes.value))

(* Whether [k] can be lowered: no trip stores a cell that another stores or that
   another reads at its own place, and no store has a gate of its own, which
   only lowering makes. *)
let is_lowered k =
  let written = List.map (fun st -> st.over.slot) k.stores in
  let is_free st =
    let reads t = t = st.over || t.fixed || not (List.mem t.slot written) in
    (not st.gated) && List.for_all reads st.terms
  in
  List.length (List.sort_uniq Int.compare written) = List.length written
  && List.for_all is_free k.stores

(* Lowers [k] for each host, and is what the buffers hold once this machine's
   instructions have run. *)
let run_lowered k =
  let sink = sink_of k in
  List.iter (fun (_, host) -> ignore (Codegen.linearize sink host)) hosts;
  let host = Run.instructions () in
  let program = Codegen.compile (Codegen.linearize sink host) host in
  let buffers = filled k in
  let ran = Run.on_host program buffers in
  (* The program takes only the buffers it reads or writes. *)
  List.map
    (fun (slot, held) ->
      (slot, Option.value (List.assoc_opt slot ran) ~default:held))
    buffers

let changes_no_value k =
  let sink = sink_of k and buffers = filled k in
  let want = Interpreter.run ~buffers sink in
  let taken (bytes, host) =
    let vectors = Store_lanes.take host sink in
    equal contents
      ~msg:(Printf.sprintf "%d bytes a register" bytes)
      want
      (Interpreter.run ~buffers vectors);
    vectors != sink
  in
  let taken = List.exists Fun.id (List.map taken hosts) in
  if is_lowered k then equal contents ~msg:"lowered" want (run_lowered k);
  let two = List.length k.stores = 2 in
  let updates { over; terms; _ } = List.mem over terms in
  cover "in vectors" taken;
  cover "two stores in vectors" (taken && two);
  cover "one end of two ranges, in vectors"
    (taken && Option.is_some k.rows && not k.apart);
  cover "the kernel's own range, in vectors" (taken && k.axis = Weak);
  cover "a row updated in vectors"
    (taken && is_lowered k && List.exists updates k.stores);
  let is_read_once { over; terms; _ } =
    List.exists (fun t -> t.fixed && t.slot = over.slot) terms
  in
  cover "a cell of the row stored, read once before it, in vectors"
    (taken && is_lowered k && List.exists is_read_once k.stores);
  cover "one trip after another" (not taken)

(* A row that each trip updates, or two of them. The vectors and the trips they
   leave load what the other stores, whatever number of trips is left. Where
   [read_once], each trip adds the first cell too, as it was before the loop. *)
let updates ~trips ~rows ~read_once dt =
  let stored slot =
    let over = { slot; off = 0; fixed = false } in
    let once = if read_once then [ { over with fixed = true } ] else [] in
    { over; terms = over :: once; adds = 1; gated = false }
  in
  {
    types = List.init slots (Fun.const dt);
    rows = None;
    trips;
    axis = Loop;
    row_inside = false;
    apart = true;
    beside = false;
    stores = List.init rows stored;
  }

let updates_rows (_, rows, read_once) =
  let check trips dt =
    let k = updates ~trips ~rows ~read_once dt in
    equal contents
      ~msg:(Format.asprintf "%a" pp k)
      (Interpreter.run ~buffers:(filled k) (sink_of k))
      (run_lowered k)
  in
  for trips = 1 to 40 do
    List.iter (check trips) (List.concat families)
  done

(* What is left alone *)

let copy ?rows ?(trips = 64) ?(beside = false) ?(gated = false) axis =
  {
    types = Dtype.[ Int32; Int32; Int32; Int32 ];
    rows;
    trips;
    axis;
    row_inside = false;
    apart = false;
    beside;
    stores =
      [
        {
          over = { slot = 0; off = 0; fixed = false };
          terms = [ { slot = 2; off = 0; fixed = false } ];
          adds = 1;
          gated;
        };
      ];
  }

let vectors k = Store_lanes.take (List.assoc 32 hosts) (sink_of k)
let is_taken k = vectors k != sink_of k
let axes = Ops.Axis_type.[ ("weak", Weak); ("serial", Loop) ]

let honours_noopt (_, axis) =
  let k = copy ~beside:true axis in
  equal bool ~msg:"optimised" true (is_taken k);
  equal bool ~msg:"under NOOPT" false
    (Setting.context [ B (Setting.noopt, true) ] (fun () -> is_taken k))

(* Threads share the trips of a loop in which every store to memory runs, an
   inner one too: the columns, where the rows are few and long. A gated store
   would need a masked one. *)
let leaves_whole () =
  let takes msg want k = equal bool ~msg want (is_taken k) in
  takes "one loop" false (copy Weak);
  takes "2 rows of 1,000,001" false (copy ~rows:2 ~trips:1_000_001 Weak);
  takes "a loop of the kernel's own" true (copy Loop);
  takes "a loop beside a store" true (copy ~beside:true Weak);
  takes "a gated store" false (copy ~gated:true Loop)

(* What is left of a store of its cell's own value takes no vectors from the
   copy beside it. *)
let beside_an_idle_store () =
  let j = Ops.range ~axis_type:Loop (Int 64) [ 1 ] in
  let cell slot = Ops.index (Shape.param ~shape:[ Int 64 ] slot Int32) [ j ] in
  let copied = Ops.store (cell 0) (Ops.load (cell 1) []) in
  let kept = Ops.store (cell 2) (Ops.load (cell 2) []) in
  let ended = Ops.end_ (Ops.group [ copied; kept ]) [ j ] in
  let kernel = Ops.kernel_info ~name:"copy" ~opts_to_apply:[] () in
  let sink = Simplify.optimized (Ops.sink ~kernel [ ended ]) in
  equal bool ~msg:"taken" true
    (Store_lanes.take (List.assoc 32 hosts) sink != sink)

let keeps_the_type (_, axis) =
  let loops = function
    | r when Ops.op r = Op.Range && Ops.axis_type r <> Upcast ->
        if Ops.axis_id r = [ 0 ] then None else Some (Ops.axis_type r)
    | _ -> None
  in
  let taken = vectors (copy ~rows:3 ~trips:67 ~beside:true axis) in
  equal bool ~msg:"the vectors' loop and the rest's" true
    (List.filter_map loops (Ops.toposort ~calls:Skip taken) = [ axis; axis ])

let () =
  exit
  @@ run "Tolk.Store_lanes"
       [
         prop "vectors change no value" ~count:400
           (Gen.with_pp pp (Gen.such_that is_ordered kernel))
           changes_no_value;
         cases "a loop updates its rows, whatever its trips"
           ~id:(fun (name, _, _) -> name)
           [
             ("one", 1, false);
             ("two", 2, false);
             ("one, and a cell read before it", 1, true);
           ]
           updates_rows;
         cases "NOOPT leaves each loop its trips" ~id:fst axes honours_noopt;
         test "the loops left whole" leaves_whole;
         test "a copy beside a store that writes nothing" beside_an_idle_store;
         cases "a loop in vectors keeps its type" ~id:fst axes keeps_the_type;
       ]
