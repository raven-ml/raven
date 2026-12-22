open Windtrap
open Tolk
open Selection_kernels

(* Kernels of one operation, of lanes and of loops, written in the host's
   instructions and run on it, against the interpreter. The suites beside this
   one hold each instruction set's listings. *)

let compile k = Selection_kernels.compile (Run.instructions ()) k
let bools = List.map Run.stored
let contents = Testable.contramap Fun.id (list Dtypes.value)

let equal_stored ?msg want out =
  let contained a = bools (Array.to_list a) in
  equal ?msg contents (contained want) (contained out)

(* One operation *)

let program =
  let made = Hashtbl.create 512 in
  fun (c : computation) width ->
    match Hashtbl.find_opt made (c.name, width) with
    | Some prg -> prg
    | None ->
        let prg = compile (one c width) in
        Hashtbl.replace made (c.name, width) prg;
        prg

(* The value of [c] on one element of each source. *)
let value_of (c : computation) =
  let parameter k (s : source) = Shape.param ~addrspace:Alu k s.dt in
  let u = c.build (List.mapi parameter c.sources) in
  fun xs ->
    match Interpreter.eval ~params:(List.mapi (fun k x -> (k, x)) xs) u with
    | #Dtype.value as v -> v
    | `Invalid -> fail "no value"

(* Every tuple of edges, then others. *)
let inputs (c : computation) =
  let sources =
    List.map (fun (s : source) -> (s, Array.of_list s.values)) c.sources
  in
  let paired =
    let stride = ref 1 in
    List.map
      (fun (_, edges) ->
        let n = Array.length edges and by = !stride in
        stride := by * n;
        Array.init steps (fun j -> edges.(j / by mod n)))
      sources
  in
  let lane ((s : source), edges) =
    let edge = Gen.of_list (Array.to_list edges) in
    let drawn =
      if s.any then Gen.frequency [ (1, edge); (1, Dtypes.value_of s.dt) ]
      else edge
    in
    Gen.array ~size:(Gen.constant steps) drawn
  in
  let rec all = function
    | [] -> Gen.constant []
    | x :: rest ->
        Gen.map (fun (x, rest) -> x :: rest) (Gen.pair (lane x) (all rest))
  in
  let pp ppf =
    List.iter (Format.fprintf ppf "%a@ " (Testable.pp (array Dtypes.value)))
  in
  (paired, Gen.with_pp pp (all sources))

let computes (c : computation) =
  let paired, others = inputs c and value = value_of c in
  prop c.name ~count:2 ~examples:[ paired ] others (fun inputs ->
      let want =
        Array.init steps (fun j -> value (List.map (fun a -> a.(j)) inputs))
      in
      let buffers = List.mapi (fun k a -> (k + 1, a)) inputs in
      List.iter
        (fun width ->
          let out = List.assoc 0 (Run.on_host (program c width) buffers) in
          let first a = Array.sub a 0 (stored width) in
          let msg = Printf.sprintf "in %d lanes" width in
          equal_stored ~msg (first want) (first out))
        widths)

(* Lanes *)

let pp_arrangement ppf a =
  let lane ppf = function
    | First k -> Format.fprintf ppf "a.%d" k
    | Second k -> Format.fprintf ppf "b.%d" k
    | Constant n -> Format.fprintf ppf "%d" n
  in
  Format.fprintf ppf "%a, %s:" Dtype.pp a.dt
    (if a.whole then "loaded whole" else "loaded apart");
  List.iter (Format.fprintf ppf " %a" lane) a.lanes

let arrangement =
  let open Gen in
  let* dt = of_list every in
  let n = held dt in
  let place = int_range 0 (n - 1) in
  let lane =
    frequency
      [
        (6, map (fun k -> First k) place);
        (6, map (fun k -> Second k) place);
        (1, map (fun c -> Constant c) (int_range 0 3));
      ]
  in
  let* length = int_range 2 n in
  let+ lanes = list ~size:(constant length) lane and+ whole = bool in
  { dt; lanes; whole }

let gathers_its_lanes a =
  let n = held a.dt in
  let count from =
    Array.init n (fun k ->
        if Dtype.is_bool a.dt then `Bool ((from + k) mod 3 = 0)
        else of_int a.dt (from + k))
  in
  let first = count 10 and second = count 60 in
  let negated = function
    | `Bool b -> `Bool (not b)
    | #Dtype.value as v -> Dtype.truncate a.dt Dtype.Value.(~-v)
  in
  let want =
    List.map
      (fun lane ->
        negated
          (match lane with
          | First k -> first.(k)
          | Second k -> second.(k)
          | Constant c -> of_int a.dt c))
      a.lanes
  in
  let out = Run.on_host (compile (gathers a)) [ (1, first); (2, second) ] in
  equal_stored (Array.of_list want) (List.assoc 0 out)

(* Conversions *)

(* A value of the places of a trip and of its lanes, before it is cast. The weak
   types have no width of their own. *)
type placed =
  | Count (* Their sum, a weak integer. *)
  | Typed of Dtype.t (* Their sum in a type. *)
  | Halves of Dtype.t
    (* The trip, and a half more in the first two lanes, in a float. *)
  | Roots of Dtype.t (* The square roots of the lanes, in a float. *)
  | Below of int (* Whether their sum is below a number. *)

type conversion = {
  placed : placed;
  from : int; (* The place of the first lane. *)
  negated : bool;
  lanes : int;
  into : Dtype.t;
}

let trips = 3

(* A row is one element longer than its lanes, so the two loops stay two. *)
let row c = c.lanes + 1

let converted c =
  let trip = range ~axis:0 trips and lane = range ~axis:1 c.lanes in
  let signed x = if c.negated then Ops.neg x else x in
  let first = signed trip and second = signed Ops.O.(lane + int c.from) in
  let value =
    match c.placed with
    | Count -> Ops.add first second
    | Typed dt -> Ops.cast (Ops.add first second) dt
    | Halves dt ->
        let half = signed (Ops.float 0.5) and none = Ops.float 0. in
        let more = Ops.where Ops.O.(lane < int 2) half none in
        Ops.add (Ops.cast first dt) (Ops.cast more dt)
    | Roots dt -> Ops.alu (Ops.cast Ops.O.(lane + int c.from) dt) Sqrt []
    | Below n -> Ops.lt (Ops.add first second) (Ops.int n)
  in
  let cell = Ops.O.((trip * int (row c)) + lane) in
  let out = at (buffer 0 (trips * row c) c.into) cell in
  let upcast =
    Opt.Split { axis = 1; amount = c.lanes; target = Upcast; top = false }
  in
  sink ~opts:[ upcast ] "converted"
    [ Ops.end_ (Ops.store out (Ops.cast value c.into)) [ trip; lane ] ]

let pp_conversion ppf c =
  let pp_placed ppf = function
    | Count -> Format.pp_print_string ppf "trip + lane"
    | Typed dt -> Format.fprintf ppf "trip + lane in %a" Dtype.pp dt
    | Halves dt -> Format.fprintf ppf "trip + 1/2 or 0 in %a" Dtype.pp dt
    | Roots dt -> Format.fprintf ppf "the root of lane in %a" Dtype.pp dt
    | Below n -> Format.fprintf ppf "trip + lane < %d" n
  in
  Format.fprintf ppf "%a as %a, %d lanes from %d%s" pp_placed c.placed Dtype.pp
    c.into c.lanes c.from
    (if c.negated then ", negated" else "")

let conversion =
  let open Gen in
  let real = of_list Dtype.[ Weak_float; Weak_float; Float32; Float64 ] in
  let* into = of_list every in
  let+ placed =
    frequency
      [
        (2, constant Count);
        (2, map (fun dt -> Typed dt) (of_list every));
        (4, map (fun dt -> Halves dt) real);
        (1, map (fun dt -> Roots dt) real);
        (1, map (fun n -> Below n) (int_range (-9) 20));
      ]
  and+ from = int_range 0 15
  (* A float below 0 has no value in an unsigned type. *)
  and+ negated = if Dtype.is_unsigned into then constant false else bool
  and+ lanes = int_range 2 16 in
  { placed; from; negated; lanes; into }

let converts_each_lane c =
  let weak_float =
    match c.placed with
    | Halves Dtype.Weak_float | Roots Dtype.Weak_float -> true
    | _ -> false
  in
  cover "a weak float into a float" (weak_float && Dtype.is_float c.into);
  cover "a weak float into an integer" (weak_float && Dtype.is_int c.into);
  cover "a weak integer" (c.placed = Count);
  let k = converted c in
  let want = Array.make (trips * row c) (of_int c.into 0) in
  let write (_, i, v) = want.(i) <- v in
  List.iter write (Interpreter.writes ~buffers:[] k);
  equal_stored want (List.assoc 0 (Run.on_host (compile k) []))

(* A fraction of no width of its own, in lanes: alone, and beside a place that
   every lane adds. *)
let fractions =
  List.map
    (fun placed ->
      { placed; from = 0; negated = false; lanes = 4; into = Float32 })
    [ Roots Weak_float; Halves Weak_float ]

(* Kernels of more *)

let writes k =
  let small dt =
    Gen.map
      (fun n -> if Dtype.is_bool dt then `Bool (n > 0) else of_int dt n)
      (Gen.int_range (-9) 9)
  in
  let rec all = function
    | [] -> Gen.constant []
    | (slot, dt, n) :: rest ->
        let a = Gen.array ~size:(Gen.constant n) (small dt) in
        Gen.map (fun (a, rest) -> (slot, a) :: rest) (Gen.pair a (all rest))
  in
  let prg = lazy (compile k.sink) in
  prop k.name ~count:5 (all k.sizes) (fun buffers ->
      let out = Run.on_host (Lazy.force prg) buffers in
      let zero : Dtype.value -> Dtype.value = function
        | `Int _ -> `Int Bigint.zero
        | `Float _ -> `Float 0.
        | `Bool _ -> `Bool false
      in
      (* Each buffer before and after the run. A program is passed none that its
         kernel neither reads nor writes. *)
      let filled (slot, a) =
        (slot, Array.copy a, Option.value (List.assoc_opt slot out) ~default:a)
      and empty (slot, a) = (slot, Array.map zero a, a) in
      let is_empty (slot, _) = not (List.mem_assoc slot buffers) in
      let runs =
        List.map filled buffers @ List.map empty (List.filter is_empty out)
      in
      let write (slot, i, v) =
        let _, want, _ = List.find (fun (s, _, _) -> s = slot) runs in
        want.(i) <- Run.stored v
      in
      List.iter write (Interpreter.writes ~buffers k.sink);
      List.iter
        (fun (slot, want, got) ->
          equal_stored ~msg:(Printf.sprintf "slot %d" slot) want got)
        runs)

let moves_runs_of_its_frame ((dt, n) as run) =
  let x = Array.init (2 * n) (fun i -> i + 1) in
  let want = Array.init n (fun i -> of_int dt ((2 * x.(i)) + x.(n + i))) in
  let buffers = [ (1, Array.map (of_int dt) x) ] in
  equal_stored want
    (List.assoc 0 (Run.on_host (compile (runs_of_frame run)) buffers))

let writes_a_run_over_itself dt =
  (* Lanes stored one by one are in no order with the loads of the others. *)
  if Option.is_none (Run.instructions ()).registers then
    skip ~reason:"this processor has no vectors" ();
  let x = Array.init 7 (fun i -> of_int dt (i + 1)) in
  let cells = Array.copy x in
  for i = 0 to 3 do
    Array.blit cells i cells 4 3
  done;
  equal_stored (Array.sub cells 4 3)
    (List.assoc 0 (Run.on_host (compile (run_over_itself dt)) [ (1, x) ]))

let reads_its_table () =
  let bytes = "\x03\x09\x01\xff" in
  let want = Array.init 4 (fun i -> of_int Uint8 (Char.code bytes.[i])) in
  equal_stored want (List.assoc 0 (Run.on_host (compile (table bytes)) []))

(* Loops *)

let counts_while ((_, dt, _, runs) as c) =
  let prg = compile (counting c) in
  List.iter
    (fun (from, until) ->
      let out = Run.on_host prg [ (0, [| of_int dt from |]) ] in
      equal_stored [| of_int dt until |] (List.assoc 0 out))
    runs

(* Counts from 3 to 10 in a register, and stores the count. *)
let counts_in_a_register () =
  let zero = Ops.int 0 in
  let count = Shape.placeholder ~slot:1 ~addrspace:Reg [ 1 ] Int32 in
  let count = Ops.after count [ Ops.store (at count zero) (i32 3) ] in
  let loop = Ops.loop 0 in
  let next = Ops.add (at (Ops.after count [ loop ]) zero) (i32 1) in
  let counted =
    Ops.backedge
      (Ops.store (at count zero) next)
      ~loop
      ~cond:(Ops.alu next Cmplt [ i32 10 ])
  in
  let store =
    Ops.store
      (at (buffer 0 1 Int32) zero)
      (at (Ops.after count [ counted ]) zero)
  in
  let out = Run.on_host (compile (sink "register_count" [ store ])) [] in
  equal_stored [| of_int Int32 10 |] (List.assoc 0 out)

(* [i + 1] through a register, stored there where [i < 3] and read on each step
   of [i], or stored and read where [2 < i], which fails on the first step,
   before anything wrote the register. *)
let stores_a_register_where first =
  let i = range 6 and zero = Ops.int 0 in
  let gate = if first then Ops.lt i (Ops.int 3) else Ops.lt (Ops.int 2) i in
  let cell = Shape.placeholder ~slot:1 ~addrspace:Reg [ 1 ] Int32 in
  let cell = Ops.after cell [ i ] in
  let set =
    Ops.store
      (at cell (Shape.valid zero gate))
      (Ops.cast (Ops.add i (Ops.int 1)) Int32)
  in
  let got = at (Ops.after cell [ set ]) zero in
  let place = if first then i else Shape.valid i gate in
  let store = Ops.store (at (buffer 0 6 Int32) place) got in
  let out =
    Run.on_host (compile (sink "gated_cell" [ Ops.end_ store [ i ] ])) []
  in
  let expected = if first then [ 1; 2; 3; 3; 3; 3 ] else [ 0; 0; 0; 4; 5; 6 ] in
  equal_stored
    (Array.of_list (List.map (of_int Int32) expected))
    (List.assoc 0 out)

let reads_back_its_frame () =
  let n = 375 in
  let numbers f = Array.init n (fun i -> of_int Dtype.Float64 (f i)) in
  let out =
    Run.on_host
      (compile (reversed_in_frame n))
      [ (1, numbers (fun i -> i * i)) ]
  in
  let last = (n - 1) * (n - 1) in
  equal_stored
    (numbers (fun i -> ((n - 1 - i) * (n - 1 - i)) - last))
    (List.assoc 0 out)

let reads_a_register_where dt =
  let out = Run.on_host (compile (gated_read dt)) [] in
  equal_stored
    (Array.of_list (List.map (of_int dt) [ 5; 1; 2; 0; 4; 5 ]))
    (List.assoc 0 out)

let joins_halves_of_one dt =
  let numbers = List.map (fun n -> of_int dt n) in
  let out =
    Run.on_host
      (compile (halves_of_one dt))
      [ (1, Array.of_list (numbers [ 1; 2; 3; 4 ])) ]
  in
  let stored slot want =
    equal_stored (Array.of_list (numbers want)) (List.assoc slot out)
  in
  stored 2 [ 2; 4; 6; 8 ];
  stored 0 [ 2; 4; 2; 4 ]

(* The sum, from 5 in registers of [lanes] elements, of the rows of [x] whose
   first element is positive. The loop has a trip for each row, or runs again
   while the trips it counted are fewer. *)
let sums_where (dt, lanes, counted) =
  let rows = [ 1; 2; 3; -1; 4; -1 ] in
  let n = List.length rows and zero = Ops.int 0 in
  let register slot n dt = Shape.placeholder ~slot ~addrspace:Reg [ n ] dt in
  let each f = Ops.group (List.init lanes (fun k -> f (Ops.int k))) in
  let sum = register 1 lanes dt in
  let five = Ops.const ~dtype:dt (of_int dt 5 :> Dtype.const) in
  let sum = Ops.after sum [ each (fun k -> Ops.store (at sum k) five) ] in
  let add_row loop row =
    let sum = Ops.after sum [ loop ] in
    let x k = at (buffer 1 (n * lanes) dt) Ops.O.((row * Ops.int lanes) + k) in
    let first = x zero in
    let gate = Ops.lt (Shape.const_like first (`Int Bigint.zero)) first in
    each (fun k ->
        Ops.store (at sum (Shape.valid k gate)) (Ops.add (at sum k) (x k)))
  in
  let summed =
    if counted then
      let i = range n in
      Ops.end_ (add_row i i) [ i ]
    else
      let trips = register 2 1 Int32 in
      let trips = Ops.after trips [ Ops.store (at trips zero) (i32 0) ] in
      let loop = Ops.loop 0 in
      let trip = at (Ops.after trips [ loop ]) zero in
      let next = Ops.add trip (i32 1) in
      Ops.backedge
        (Ops.group [ add_row loop trip; Ops.store (at trips zero) next ])
        ~loop
        ~cond:(Ops.lt next (i32 n))
  in
  let sum = Ops.after sum [ summed ] in
  let out k = Ops.store (at (buffer 0 lanes dt) k) (at sum k) in
  let x = List.concat_map (fun v -> List.init lanes (fun _ -> v)) rows in
  let out =
    Run.on_host
      (compile (sink "gated_sum" [ each out ]))
      [ (1, Array.of_list (List.map (of_int dt) x)) ]
  in
  equal_stored (Array.make lanes (of_int dt 15)) (List.assoc 0 out)

(* Blocks *)

(* A launch of [groups] blocks of [threads] iterations each runs those of the
   loop's own it numbers: blocks past the loop's end run none. *)
let runs_its_blocks (groups, threads) =
  let n = 10 in
  let i = range n in
  let x = Ops.add (at (buffer 1 n Int32) i) (i32 100) in
  let prg =
    compile
      (sink "blocks" [ Ops.end_ (Ops.store (at (buffer 0 n Int32) i) x) [ i ] ])
  in
  let image = require_ok (Rig.Image.load Rig.host (Uops.binary_of prg)) in
  let fn = require_some (Rig.Image.resolve image Codegen.symbol) in
  let s =
    Rig.Submission.(
      make Rig.host
        [| launch ~refs:[| write 0 ~at:0; read 1 ~at:8 |] fn ~params:24 |])
  in
  let params = Bytes.make 24 '\000' in
  Bytes.set_int32_le params 20 (Int32.of_int n);
  let ints f = Array.init n (fun i -> of_int Int32 (f i)) in
  let out = Run.buffer Rig.host Int32 (ints (fun _ -> -1)) in
  let buffers = [| out; Run.buffer Rig.host Int32 (ints Fun.id) |] in
  let args =
    {
      Rig.Submission.groups = (groups, 1, 1);
      threads = (threads, 1, 1);
      shared = 0;
      params;
    }
  in
  ignore (Rig.submit s ~buffers ~args:[| args |] : Rig.Point.t);
  let want = ints (fun i -> if i < groups * threads then 100 + i else -1) in
  equal (array Dtypes.value) want (Run.values Int32 out)

(* Compilation *)

let prints_its_listing () =
  let k =
    sink "printed" [ Ops.store (at (buffer 0 1 Int32) (Ops.int 0)) (i32 7) ]
  in
  let prg =
    Setting.context
      [ B (Setting.debug, 4) ]
      (fun () -> Codegen.to_program k (Run.instructions ()))
  in
  Windtrap.contains ~sub:(listing prg) (output ())

(* Domains that compile the same kernels at once write the code that one
   writes. *)
let compiles_on_domains () =
  ignore (Run.instructions ());
  let binaries () =
    List.filteri (fun i _ -> i < 8) kernels
    |> List.map (fun k -> Uops.binary_of (compile k.sink))
  in
  let alone = binaries () in
  let domains = List.init 4 (fun _ -> Domain.spawn binaries) in
  List.iter (fun d -> equal (list string) alone (Domain.join d)) domains

(* The doubles of a row of 8, staged in shared memory, wait at a barrier for a
   workgroup's other threads, and the host's has none. *)
let sums_staged_rows () =
  let i = range 4 and j axis = Ops.range ~axis_type:Loop (Int 8) [ axis ] in
  let x = at (buffer 1 32 Float32) Ops.O.((i * int 8) + j 1) in
  let opts = { Ops.device = None; addrspace = Dtype.Local; keep = Whole } in
  let doubles = Ops.stage ~opts (Ops.add x x) [ j 1 ] in
  let sum = Ops.reduce (at doubles (j 2)) Op.Add [ j 2 ] in
  let out = at (buffer 0 4 Float32) i in
  let k = sink "staged" [ Ops.end_ (Ops.store out sum) [ i ] ] in
  let floats n f = Array.init n (fun i -> `Float (Float.of_int (f i))) in
  let buffers = [ (0, floats 4 (Fun.const 0)); (1, floats 32 Fun.id) ] in
  equal (array Dtypes.value)
    (floats 4 (fun i -> (128 * i) + 56))
    (List.assoc 0 (Run.on_host (compile k) buffers))

let refuses_to_call (_, k) =
  raises_match (Exn.invalid_arg ~sub:" has no instruction for") (fun () ->
      compile k)

let () =
  let tile (h, w) = Printf.sprintf "%d x %d" h w in
  exit
  @@ run "Selection"
       [
         group "an operation is what the interpreter computes"
           (List.map computes computations);
         prop "a vector holds the lanes it is made of" ~count:300
           ~examples:(List.concat_map patterns every)
           (Gen.with_pp pp_arrangement arrangement)
           gathers_its_lanes;
         prop "a vector converts as its lanes do" ~count:200 ~examples:fractions
           (Gen.with_pp pp_conversion conversion)
           converts_each_lane;
         group "a kernel writes what the interpreter computes"
           (List.map writes (kernels @ chosen @ folded));
         cases "a kernel reads and writes in its frame"
           ~id:(fun (dt, n) -> Format.asprintf "%d %a" n Dtype.pp dt)
           runs moves_runs_of_its_frame;
         test "a kernel reads the far end of its frame" reads_back_its_frame;
         cases "a kernel writes 3 lanes over some it read" ~id:Dtype.name
           overlaps writes_a_run_over_itself;
         test "a kernel reads its table" reads_its_table;
         cases "a loop runs again while"
           ~id:(fun (name, _, _, _) -> name)
           countings counts_while;
         test "a loop counts in a register" counts_in_a_register;
         cases "a register is stored where a gate holds, the first step"
           ~id:string_of_bool [ true; false ] stores_a_register_where;
         cases "a register is read on each trip whose gate holds" ~id:Dtype.name
           Dtype.[ Int32; Float32 ]
           reads_a_register_where;
         cases "two halves of one vector stand beside each other" ~id:Dtype.name
           Dtype.[ Int32; Float32 ]
           joins_halves_of_one;
         cases "a register keeps its sum on the trips whose gate fails"
           ~id:(fun (dt, lanes, counted) ->
             Format.asprintf "%d of %a, %s" lanes Dtype.pp dt
               (if counted then "counted" else "while"))
           [
             (Int32, 1, true);
             (Int32, 1, false);
             (Float32, 8, true);
             (Float32, 8, false);
           ]
           sums_where;
         cases "a launch runs the iterations its blocks number, of 10" ~id:tile
           [ (1, 10); (3, 4); (10, 1); (4, 4); (7, 2); (2, 3) ]
           runs_its_blocks;
         test "a value staged in shared memory is read back" sums_staged_rows;
         test "DEBUG=4 prints the listing" prints_its_listing;
         test "domains that compile at once write what one writes"
           compiles_on_domains;
         cases "raises Invalid_argument on a call with" ~id:fst uncallable
           refuses_to_call;
       ]
