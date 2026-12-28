open Windtrap
open Tolk
open Selection_kernels

type machine = {
  renderer : unit -> Renderer.t;
  run :
    Ops.t -> (int * Dtype.value array) list -> (int * Dtype.value array) list;
  widths : int list;
  threads : int list;
}

let compile m k = Selection_kernels.compile (m.renderer ()) k
let bools = List.map Run.stored
let contents = Testable.contramap Fun.id (list Dtypes.value)

let equal_stored ?msg want out =
  let contained a = bools (Array.to_list a) in
  equal ?msg contents (contained want) (contained out)

(* One operation *)

let program m =
  let made = Hashtbl.create 512 in
  fun (c : computation) threads width ->
    match Hashtbl.find_opt made (c.name, threads, width) with
    | Some prg -> prg
    | None ->
        let prg = compile m (one ~threads c width) in
        Hashtbl.replace made (c.name, threads, width) prg;
        prg

(* The value of [c] on one element of each source. *)
let value_of (c : computation) =
  let parameter k (s : source) = Shape.param ~addrspace:Alu k s.dt in
  let u = c.build (List.mapi parameter c.sources) in
  fun xs ->
    match Interpreter.eval ~params:(List.mapi (fun k x -> (k, x)) xs) u with
    | #Dtype.value as v -> v
    | `Invalid -> fail "no value"

(* The tuples of edges, each edge of one source beside plain values of the
   others, then others.

   Three floats have more tuples of edges than a buffer has places. Those it
   holds are spread evenly, so that no source keeps to its first edges. *)
let inputs (c : computation) =
  let sources =
    List.map (fun (s : source) -> (s, Array.of_list s.values)) c.sources
  in
  let count (_, edges) = Array.length edges in
  let tuples = List.fold_left (fun n s -> n * count s) 1 sources in
  (* A prime, so that no tuple comes twice before each has come once. *)
  let apart = 7919 in
  let paired =
    let stride = ref 1 in
    List.map
      (fun ((_, edges) as s) ->
        let n = count s and by = !stride in
        stride := by * n;
        Array.init steps (fun j -> edges.(j * apart mod tuples / by mod n)))
      sources
  in
  let beside =
    let of_source k ((s : source), edges) =
      let plain = Array.of_list (if s.any then plain s.dt else s.values) in
      let value j =
        let turn = j / List.length sources in
        if j mod List.length sources = k then
          edges.(turn mod Array.length edges)
        else plain.((j + (k * (turn + 1))) mod Array.length plain)
      in
      Array.init steps value
    in
    List.mapi of_source sources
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
  ([ paired; beside ], Gen.with_pp pp (all sources))

let computes m (c : computation) =
  let program = program m in
  let examples, others = inputs c and value = value_of c in
  prop c.name ~count:2 ~examples others (fun inputs ->
      let want =
        Array.init steps (fun j -> value (List.map (fun a -> a.(j)) inputs))
      in
      let buffers = List.mapi (fun k a -> (k + 1, a)) inputs in
      let run threads width =
        let out = List.assoc 0 (m.run (program c threads width) buffers) in
        let first a = Array.sub a 0 (stored width) in
        let msg = Printf.sprintf "in %d lanes, by %d threads" width threads in
        equal_stored ~msg (first want) (first out)
      in
      List.iter (fun threads -> List.iter (run threads) m.widths) m.threads)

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
  let apart =
    let* length = int_range 2 n in
    list ~size:(constant length) lane
  in
  (* The half of a vector, and up to as many lanes in order from any place. *)
  let half = n / 2 in
  let halves =
    let* length = int_range 1 half in
    let+ from = of_list [ 0; half ]
    and+ k = int_range 0 (n - length)
    and+ alone = bool in
    let high i = if alone then First (k + i) else Second (k + i) in
    List.init half (fun i -> First (from + i)) @ List.init length high
  in
  let+ lanes = frequency [ (1, apart); (1, halves) ] and+ whole = bool in
  { dt; lanes; whole }

(* The second half of the lanes of [a], where it is of one vector in order, may
   be short, and may start within a half of it. *)
let covers_halves a =
  let half = held a.dt / 2 in
  let width = 8 * Dtype.itemsize a.dt in
  let covers what cond =
    cover (Printf.sprintf "a half of %d-bit lanes that %s" width what) cond
  in
  match List.drop half a.lanes with
  | (First k | Second k) :: _ as high ->
      let follows i = function
        | First k' | Second k' -> k' = k + i
        | Constant _ -> false
      in
      let in_order = List.for_all Fun.id (List.mapi follows high) in
      covers "is short" (in_order && List.length high < half);
      covers "starts within one" (in_order && k mod half > 0)
  | _ -> ()

(* [n] values of [dt], the numbers from [from]. *)
let counted dt from n =
  Array.init n (fun k ->
      if Dtype.is_bool dt then `Bool ((from + k) mod 3 = 0)
      else of_int dt (from + k))

let negative dt = function
  | `Bool b -> `Bool (not b)
  | #Dtype.value as v -> Dtype.truncate dt Dtype.Value.(~-v)

let negates m (dt, n) =
  let x = counted dt 10 n in
  let out = m.run (compile m (negative_run dt n)) [ (1, x) ] in
  equal_stored (Array.map (negative dt) x) (List.assoc 0 out)

let gathers_its_lanes m a =
  let n = held a.dt in
  let first = counted a.dt 10 n and second = counted a.dt 60 n in
  let want =
    List.map
      (fun lane ->
        negative a.dt
          (match lane with
          | First k -> first.(k)
          | Second k -> second.(k)
          | Constant c -> of_int a.dt c))
      a.lanes
  in
  let out = m.run (compile m (gathers a)) [ (1, first); (2, second) ] in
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

let converts_each_lane m c =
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
  equal_stored want (List.assoc 0 (m.run (compile m k) []))

(* A fraction of no width of its own, in lanes: alone, and beside a place that
   every lane adds. *)
let fractions =
  List.map
    (fun placed ->
      { placed; from = 0; negated = false; lanes = 4; into = Float32 })
    [ Roots Weak_float; Halves Weak_float ]

(* Kernels of more *)

let writes ?(in_order = false) m k =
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
  let prg = lazy (compile m k.sink) in
  prop k.name ~count:5 (all k.sizes) (fun buffers ->
      let out = m.run (Lazy.force prg) buffers in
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
      let ran =
        let start = List.map (fun (slot, want, _) -> (slot, want)) runs in
        if in_order then Interpreter.run ~buffers:start k.sink
        else (
          List.iter write (Interpreter.writes ~buffers k.sink);
          start)
      in
      List.iter
        (fun (slot, _, got) ->
          let msg = Printf.sprintf "slot %d" slot in
          equal_stored ~msg (List.assoc slot ran) got)
        runs)

let moves_runs_of_its_frame m ((dt, n) as run) =
  let x = Array.init (2 * n) (fun i -> i + 1) in
  let want = Array.init n (fun i -> of_int dt ((2 * x.(i)) + x.(n + i))) in
  let buffers = [ (1, Array.map (of_int dt) x) ] in
  equal_stored want
    (List.assoc 0 (m.run (compile m (runs_of_frame run)) buffers))

let writes_a_run_over_itself m dt =
  (* Lanes stored one by one are in no order with the loads of the others. *)
  if Option.is_none (m.renderer ()).registers then
    skip ~reason:"this processor has no vectors" ();
  let x = Array.init 7 (fun i -> of_int dt (i + 1)) in
  let cells = Array.copy x in
  for i = 0 to 3 do
    Array.blit cells i cells 4 3
  done;
  equal_stored (Array.sub cells 4 3)
    (List.assoc 0 (m.run (compile m (run_over_itself dt)) [ (1, x) ]))

(* Indices *)

(* The element of a buffer in [memory] at each of [places]. Its index, of type
   [of_], adds [plus] to a base, which a buffer holds or, if [multiplied], is
   [high * most + high + low], where [most] is the greatest integer of half the
   width, and [high] and [low] are the base's halves. Each step may wrap. *)
type gather = {
  memory : Dtype.addr_space;
  of_ : Dtype.t;
  plus : Dtype.value;
  multiplied : bool;
  dt : Dtype.t;
  values : Dtype.value array;
  places : int array;
}

(* The unsigned integers of half the width of [dt]. *)
let half dt =
  match Dtype.bitsize dt with
  | 16 -> Some Dtype.Uint8
  | 32 -> Some Uint16
  | 64 -> Some Uint32
  | _ -> None

let gather =
  let open Gen in
  let* memory = of_list Dtype.[ Global; Local; Reg ] in
  let* of_ =
    frequency
      [ (2, of_list ~pp:Dtype.pp Dtype.ints); (1, constant Dtype.Int32) ]
  in
  let* dt = of_list ~pp:Dtype.pp every in
  let* n = int_range 1 9 in
  (* Its bytes are half of what an address counts, if [of_] is as wide. *)
  let half_around =
    Bigint.(Dtype.Value.to_z (Dtype.min of_) / of_int (Dtype.itemsize dt))
  in
  let* plus =
    frequency
      [
        (2, of_list (edges of_));
        (1, constant (Dtype.min of_));
        (1, constant (`Int half_around));
        (1, Dtypes.value_of of_);
      ]
  in
  let+ values = array ~size:(constant n) (Dtypes.value_of dt)
  and+ places = array ~size:(int_range 1 9) (int_range 0 (n - 1))
  and+ multiplied = bool in
  let multiplied = multiplied && Option.is_some (half of_) in
  { memory; of_; plus; multiplied; dt; values; places }

let pp_gather ppf g =
  Format.fprintf ppf "%a, %d elements of %s at %a of %a, %a added to %s"
    Dtype.pp g.dt (Array.length g.values)
    (match g.memory with
    | Global -> "global memory"
    | Local -> "shared memory"
    | _ -> "the frame")
    (Testable.pp (array int))
    g.places Dtype.pp g.of_ (Testable.pp Dtypes.value) g.plus
    (if g.multiplied then "a product" else "an element")

let gathers_at_indices m g =
  let n = Array.length g.values and trips = Array.length g.places in
  let held = buffer 1 n g.dt in
  let from =
    if g.memory = Global then held
    else
      let own = Shape.placeholder ~slot:3 ~addrspace:g.memory [ n ] g.dt in
      let k = range ~axis:1 n in
      let filled = Ops.store (at own k) (Ops.load (at held k) []) in
      Ops.after own [ Ops.end_ filled [ k ] ]
  in
  let i = range trips in
  let base k = Dtype.Value.(of_int k + -g.plus) in
  let bits k = Dtype.Value.to_z (Dtype.truncate g.of_ (base k)) in
  let held slot dt = Ops.load (at (buffer slot trips dt) i) [] in
  let past, pasts =
    match half g.of_ with
    | Some dt when g.multiplied ->
        let factor slot = Ops.cast (held slot dt) g.of_ in
        let high = factor 2 and most = factor 3 and low = factor 4 in
        let w = Dtype.bitsize dt in
        let halves from k = `Int (Bigint.extract (bits k) from w) in
        ( Ops.O.((high * most) + high + low),
          [
            (2, Array.map (halves w) g.places);
            (3, Array.map (Fun.const (Dtype.max dt)) g.places);
            (4, Array.map (halves 0) g.places);
          ] )
    | _ -> (held 2 g.of_, [ (2, Array.map (fun k -> `Int (bits k)) g.places) ])
  in
  let place = Ops.add past (Ops.const ~dtype:g.of_ (g.plus :> Dtype.const)) in
  let x = Ops.load (at from place) [] in
  let store = Ops.end_ (Ops.store (at (buffer 0 trips g.dt) i) x) [ i ] in
  let out =
    m.run (compile m (sink "gather" [ store ])) ((1, g.values) :: pasts)
  in
  cover "a signed index wraps"
    (Dtype.mem g.of_ Dtype.sints
    && Array.exists (fun k -> Dtype.Value.(Dtype.max g.of_ < base k)) g.places);
  cover "a product of 32 bits wraps below 0"
    (g.multiplied && g.of_ = Int32
    && Array.exists (fun k -> Dtype.Value.(base k < of_int 0)) g.places);
  cover "narrow, in shared memory" (g.memory = Local && Dtype.itemsize g.of_ < 4);
  cover "narrow, in the frame" (g.memory = Reg && Dtype.itemsize g.of_ < 4);
  equal_stored (Array.map (Array.get g.values) g.places) (List.assoc 0 out)

(* Runs of [lanes] elements of 256, each run copied from the index a byte holds:
   the element past the last is the first. *)
type wrapped = {
  lanes : int;
  copied : Dtype.t;
  table : Dtype.value array;
  starts : int array;
}

let wrapped =
  let open Gen in
  let* copied = of_list ~pp:Dtype.pp every in
  let+ lanes = int_range 2 16
  and+ table = array ~size:(constant 256) (Dtypes.value_of copied)
  and+ starts =
    array ~size:(int_range 1 9)
      (frequency [ (1, int_range 0 255); (1, int_range 241 255) ])
  in
  { lanes; copied; table; starts }

let pp_wrapped ppf w =
  Format.fprintf ppf "%d of %a from each of %a" w.lanes Dtype.pp w.copied
    (Testable.pp (array int))
    w.starts

let reads_past_the_last m { lanes; copied; table; starts } =
  let trips = Array.length starts in
  let i = range trips in
  let start = Ops.load (at (buffer 2 trips Uint8) i) [] in
  let copy k =
    let x = at (buffer 1 256 copied) (Ops.add start (Ops.int ~dtype:Uint8 k)) in
    let into = Ops.O.((i * int lanes) + int k) in
    Ops.store (at (buffer 0 (trips * lanes) copied) into) (Ops.load x [])
  in
  let copies = Ops.end_ (Ops.group (List.init lanes copy)) [ i ] in
  let out =
    m.run
      (compile m (sink "wrapped" [ copies ]))
      [ (1, table); (2, Array.map (fun k -> `Int (Bigint.of_int k)) starts) ]
  in
  cover "past the last" (Array.exists (fun k -> k + lanes > 256) starts);
  let want j = table.((starts.(j / lanes) + (j mod lanes)) land 255) in
  equal_stored (Array.init (trips * lanes) want) (List.assoc 0 out)

(* The element of a buffer at each place [k]. Its index, of 64 bits, is [k] and
   some turns of 2^32, from [least] to [most], and is cut to the 32 bits of
   [cut], which leaves [k]. Where [cut] holds [least] and [most], the cut keeps
   every index. *)
type cut_index = {
  cut : Dtype.t;
  least : Bigint.t;
  most : Bigint.t;
  turned : (int * int) array;
}

let elements = 9
let turn = Bigint.(one lsl 32)
let index_of (k, turns) = Bigint.(of_int k + (of_int turns * turn))
let least_of dt = Dtype.Value.to_z (Dtype.min dt)
let most_of dt = Dtype.Value.to_z (Dtype.max dt)

let cut_index =
  let open Gen in
  let last = Bigint.of_int (elements - 1) in
  let* cut = of_list ~pp:Dtype.pp Dtype.[ Int32; Uint32 ] in
  let bottom = least_of cut and top = most_of cut in
  let* least = of_list Bigint.[ zero; bottom; neg turn; least_of Dtype.Int64 ]
  and+ most = of_list Bigint.[ last; top; turn + last; most_of Dtype.Int64 ] in
  let is_held x = Bigint.(least <= index_of x && index_of x <= most) in
  let turned turns = List.init elements (fun k -> (k, turns)) in
  let held = List.filter is_held (List.concat_map turned [ -1; 0; 1 ]) in
  let+ turned = array ~size:(int_range 1 9) (of_list held) in
  { cut; least; most; turned }

let pp_cut_index ppf c =
  Format.fprintf ppf "%a of %a to %a, cut to %a"
    (Testable.pp (array (pair int int)))
    c.turned Bigint.pp_print c.least Bigint.pp_print c.most Dtype.pp c.cut

let reads_at_a_cut_index m { cut; least; most; turned } =
  let trips = Array.length turned in
  let i = range trips in
  let int64 n = Ops.const ~dtype:Int64 (`Int n) in
  let place =
    let x = Ops.load (at (buffer 2 trips Int64) i) [] in
    let x = Ops.where Ops.O.(x < int64 least) (int64 least) x in
    Ops.cast (Ops.where Ops.O.(int64 most < x) (int64 most) x) cut
  in
  let x = Ops.load (at (buffer 1 elements Int32) place) [] in
  let store = Ops.end_ (Ops.store (at (buffer 0 trips Int32) i) x) [ i ] in
  let values = Array.init elements (fun k -> of_int Int32 (100 + k)) in
  let indices = Array.map (fun x -> `Int (index_of x)) turned in
  let out =
    m.run (compile m (sink "cut" [ store ])) [ (1, values); (2, indices) ]
  in
  cover "the cut keeps every index"
    Bigint.(least_of cut <= least && most <= most_of cut);
  cover "an index past 2^31" (Array.exists (fun (_, n) -> n > 0) turned);
  cover "an index below -2^31" (Array.exists (fun (_, n) -> n < 0) turned);
  equal_stored (Array.map (fun (k, _) -> values.(k)) turned) (List.assoc 0 out)

(* A buffer read and written at [(int32) y + 5], for words [y] that have a sign
   bit and that have none, where that place is in the buffer. *)
let indexes_by_signed_words m () =
  let words = List.map (of_int Dtype.Uint32) in
  let ys = words [ 0; 0x7fff_ffff; 0x8000_0000; 0xffff_fffb ] in
  let trips = List.length ys in
  let i = range trips in
  let y = Ops.load (at (buffer 2 trips Uint32) i) [] in
  let place = Ops.add (Ops.cast y Int32) (i32 5) in
  let is_inside = Ops.O.((i32 (-1) < place) land (place < i32 elements)) in
  let place = Shape.valid place is_inside in
  let read = Ops.load (at (buffer 1 elements Int32) place) [] in
  let stores =
    [
      Ops.store (at (buffer 0 trips Int32) i) read;
      Ops.store (at (buffer 3 elements Int32) place) (Ops.cast i Int32);
    ]
  in
  let k = sink "signed_words" [ Ops.end_ (Ops.group stores) [ i ] ] in
  let buffers =
    [
      (0, Array.make trips (of_int Int32 9));
      (1, Array.init elements (fun k -> of_int Int32 (100 + k)));
      (2, Array.of_list ys);
      (3, Array.make elements (of_int Int32 9));
    ]
  in
  let want = List.map (fun (slot, a) -> (slot, Array.copy a)) buffers in
  let write (slot, i, v) = (List.assoc slot want).(i) <- v in
  List.iter write (Interpreter.writes ~buffers k);
  let out = m.run (compile m k) buffers in
  let agrees slot =
    let msg = Printf.sprintf "slot %d" slot in
    equal_stored ~msg (List.assoc slot want) (List.assoc slot out)
  in
  List.iter agrees [ 0; 3 ]

(* Loops *)

let counts_while m ((_, dt, _, runs) as c) =
  let prg = compile m (counting c) in
  List.iter
    (fun (from, until) ->
      let out = m.run prg [ (0, [| of_int dt from |]) ] in
      equal_stored [| of_int dt until |] (List.assoc 0 out))
    runs

let counts_each_step m (times, n) =
  let prg = compile m (counted_each_step ~times n) in
  let counts from =
    let count x k = Int.max (x + 1) (5 * (k + 1)) in
    let until = List.fold_left count from (List.init times Fun.id) in
    let given =
      [ (0, Array.make n (of_int Int32 9)); (1, [| of_int Int32 from |]) ]
    in
    equal_stored
      (Array.make n (of_int Int32 until))
      (List.assoc 0 (m.run prg given))
  in
  List.iter counts [ 1; 7; 20 ]

let sums_in_lanes m (_, k, left) =
  let ints l = Array.of_list (List.map (of_int Int32) l) in
  let prg = compile m k in
  let sums xs =
    let left = left xs in
    let nines = List.map (Fun.const 9) left in
    let out = m.run prg [ (0, ints nines); (1, ints xs) ] in
    equal_stored (ints left) (List.assoc 0 out)
  in
  List.iter sums [ [ 1; 5; 0; 9; 1; 0; 2; 7 ]; List.init 8 (Fun.const 0) ]

(* 300 values are more than any processor here has registers for. *)
let leaves_after_its_own_trips m (threads, held) =
  let from = [| 9; -3; 10; 4; 0; 25; 8; 3 |] in
  let own = Array.init (8 * held) (fun k -> (k * 7 mod 23) - 11) in
  let of_step i =
    let mine = Array.sub own (i * held) held in
    let all = Array.fold_left ( + ) 0 mine in
    let rec trip count sum =
      let count = count + 1 in
      let sum = sum + (all * count) in
      if count < 10 then trip count sum else sum + all + count
    in
    trip from.(i) 0
  in
  let ints = Array.map (of_int Dtype.Int32) in
  let out = m.run (compile m (leaving ~threads ~held)) in
  equal_stored
    (ints (Array.init 8 of_step))
    (List.assoc 0 (out [ (1, ints from); (2, ints own) ]))

let keeps_what_it_read m (threads, again) =
  let a = Array.init 8 (fun i -> 100 + (7 * i)) in
  let b = Array.init 8 (fun i -> (5 * i) - 17) in
  let of_step i =
    let first = i - (i mod threads) in
    a.(first) - if again then b.(first) else 0
  in
  let ints = Array.map (of_int Dtype.Int32) in
  let out = m.run (compile m (overwritten ~threads ~again)) in
  equal_stored
    (ints (Array.init 8 of_step))
    (List.assoc 0 (out [ (1, ints a); (2, ints b) ]))

let counts_its_own_trips m (threads, held) =
  let trips = [| 3; 0; 5; 1; 0; 8; 2; 4 |] in
  let own = Array.init (8 * held) (fun k -> (k * 7 mod 23) - 11) in
  let sum n f = List.fold_left ( + ) 0 (List.init n f) in
  let of_step i =
    let own k = own.((i * held) + k) in
    let trip r j = j + sum held (fun k -> (own k lxor j) + r) in
    sum 3 (fun r -> r + sum trips.(i) (trip r)) + sum held own
  in
  let ints = Array.map (of_int Dtype.Int32) in
  let out = m.run (compile m (counting_apart ~threads ~held)) in
  equal_stored
    (ints (Array.init 8 of_step))
    (List.assoc 0 (out [ (1, ints trips); (2, ints own) ]))

(* Lengths whose low 32 bits alone would be those of another. *)
let keeps_a_long_length m x =
  let ints = Array.map (of_int Dtype.Int32) in
  let out =
    m.run
      (compile m counts_a_long_length.sink)
      [ (0, ints (Array.make 5 (-1))); (1, [| of_int Int8 x |]) ]
  in
  let want i = if x = 0 && i < 3 then i else -1 in
  equal_stored (ints (Array.init 5 want)) (List.assoc 0 out)

(* Counts from 3 to 10 in a register, and stores the count. *)
let counts_in_a_register m () =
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
  let out = m.run (compile m (sink "register_count" [ store ])) [] in
  equal_stored [| of_int Int32 10 |] (List.assoc 0 out)

(* [i + 1] through a register, stored there where [i < 3] and read on each step
   of [i], or stored and read where [2 < i], which fails on the first step,
   before anything wrote the register. *)
let stores_a_register_where m first =
  let i = Ops.range (Int 6) [ 0 ] and zero = Ops.int 0 in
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
  let out = m.run (compile m (sink "gated_cell" [ Ops.end_ store [ i ] ])) [] in
  let expected = if first then [ 1; 2; 3; 3; 3; 3 ] else [ 0; 0; 0; 4; 5; 6 ] in
  equal_stored
    (Array.of_list (List.map (of_int Int32) expected))
    (List.assoc 0 out)

let stores_on_each_trip m trips (_, k, stored) =
  let ints l = Array.of_list (List.map (of_int Int32) l) in
  let k = compile m k in
  let stores trips =
    let nines = ints (List.map (Fun.const 9) trips) in
    let held = List.map (fun (slot, _) -> (slot, nines)) stored in
    let out = m.run k ((1, ints trips) :: held) in
    List.iter
      (fun (slot, f) ->
        equal_stored (ints (List.mapi f trips)) (List.assoc slot out))
      stored
  in
  List.iter stores trips

(* Rows of which each stores one of two values, in as many trips as it is told,
   by a condition of its own. *)
type sides = {
  of_ : Dtype.t;
  first : string;
  second : string;
  gate : string option;
  moved : bool;
  chosen : bool array;
  trips : int array;
  seed : int;
}

let pp_sides ppf s =
  Format.fprintf ppf
    "%a, %s or %s, stored %s%s, the first where %a, trips %a, seed %d" Dtype.pp
    s.of_ s.first s.second
    (Option.fold s.gate ~none:"always" ~some:(( ^ ) "where not 0: "))
    (if s.moved then ", 0 further" else "")
    (Testable.pp (array bool))
    s.chosen
    (Testable.pp (array int))
    s.trips s.seed

let columns = 5

(* Half the types have 64 bits, whose late folds every run must draw. *)
let sides =
  let open Gen in
  let* rows = int_range 1 6 in
  let of_rows x = array ~size:(constant rows) x in
  let type_of dts = of_list ~pp:Dtype.pp dts in
  let+ of_ =
    frequency [ (2, type_of Dtype.ints); (1, type_of [ Int64; Uint64 ]) ]
  and+ first = of_list (List.map fst folds)
  and+ second = of_list (List.map fst folds)
  and+ gate = option (of_list (List.map fst folds))
  and+ moved = bool
  and+ chosen = of_rows bool
  and+ trips = of_rows (int_range 0 columns)
  and+ seed = int_range 0 1000 in
  { of_; first; second; gate; moved; chosen; trips; seed }

let folds_late name = List.mem name [ "or -1"; "and 0" ]

let covers_late s =
  let is_wide = Dtype.bitsize s.of_ = 64 in
  cover "a side that folds late in 64 bits"
    (is_wide && (folds_late s.first || folds_late s.second));
  cover "a gate that folds late in 64 bits"
    (is_wide && Option.fold s.gate ~none:false ~some:folds_late);
  cover "a place that folds late in 64 bits" (is_wide && s.moved)

let kernel_of_sides ~by s =
  let fold name = List.assoc name folds in
  let rows = Array.length s.trips in
  let gate = Option.map fold s.gate in
  sided s.of_ ~rows ~columns ~by ~gate ~moved:s.moved (fold s.first)
    (fold s.second)

(* A row a thread, which computes in its own registers what it reads, and all
   the rows in one, whose values a GPU may compute once for a group. *)
let rows_run ~by_threads =
  Ops.Axis_type.(if by_threads then [ Weak; Local ] else [ Weak ])

(* The effects of [body] itself, the ends of the loops in it among them. *)
let rec effects body =
  match Ops.op body with
  | Op.Store | Op.Call | Op.End | Op.Backedge -> [ body ]
  | _ when Ops.dtype body = Dtype.Void -> List.concat_map effects (Ops.src body)
  | _ -> []

(* Nothing but what an effect reads orders it after the test of its branch. *)
let selects_behind_its_test (ren : Renderer.t) s =
  covers_late s;
  rows_run ~by_threads:ren.has_local
  |> List.iter @@ fun by ->
     let sink = Codegen.full_rewrite_to_sink (kernel_of_sides ~by s) ren in
     let sink =
       if ren.packed_args then
         let info = Shape.program_info_of_sink ~target:ren.target sink in
         Codegen.pack_args sink info.params
       else sink
     in
     let selected =
       match ren.output with
       | Instructions isa -> Isa.select isa sink
       | Source _ -> fail "a renderer of sources selects no instructions"
     in
     let loose e =
       match Ops.src e with
       | body :: ranges when Ops.is Op.End e ->
           let branches = List.filter Isa.is_branch ranges in
           let is_loose u =
             let held = Ops.ranges u in
             not (List.for_all (fun b -> Ops.Nodes.mem b held) branches)
           in
           List.filter is_loose (effects body)
       | _ -> []
     in
     let nodes = Ops.toposort ~calls:Skip selected in
     cover "a branch" (List.exists Isa.is_branch nodes);
     equal (list string) [] (List.map Uir.render (List.concat_map loose nodes))

let selected name ren =
  prop (Printf.sprintf "a row's store is selected behind its test, for %s" name)
    ~count:150 (Gen.with_pp pp_sides sides) (fun s ->
      selects_behind_its_test (ren ()) s)

let stores_its_side m s =
  let rows = Array.length s.trips in
  let st = Random.State.make [| s.seed |] in
  let held _ = of_int s.of_ (Random.State.int st 200 - 100) in
  let of_columns () = Array.init (rows * columns) held in
  let flag is_first = of_int Uint8 (if is_first then 3 else 1) in
  let before = of_columns () in
  let buffers =
    [
      (0, Array.copy before);
      (1, of_columns ());
      (2, of_columns ());
      (3, Array.map flag s.chosen);
      (4, Array.map (of_int Int32) s.trips);
    ]
  in
  covers_late s;
  cover "a side in a loop of no trip" (Array.mem 0 s.trips);
  cover "both sides"
    (Array.exists Fun.id s.chosen && not (Array.for_all Fun.id s.chosen));
  rows_run ~by_threads:(List.exists (( < ) 1) m.threads)
  |> List.iter @@ fun by ->
     let k = kernel_of_sides ~by s in
     let want = Array.copy before in
     let write (_, i, v) = want.(i) <- Run.stored v in
     List.iter write (Interpreter.writes ~buffers k);
     (* A kernel whose every store folds away takes no buffer. *)
     List.assoc_opt 0 (m.run (compile m k) buffers)
     |> Option.value ~default:before
     |> equal_stored want

(* Rows of 8, whose places a loop of 4 trips reaches with an offset of 2. *)
let width = 8

let pp_renewed ppf (r : renewed) =
  Format.fprintf ppf
    "%d trips by %s, a row in %s changed by %a, then its element %d t + %d \
     into %d t + %d"
    r.trips
    (if r.counted then "a count" else "a range")
    (if r.held then "registers" else "memory")
    Ops.Axis_type.pp r.each r.step r.from r.step r.into

let renewals =
  let open Gen in
  let+ trips = int_range 1 4
  and+ held = bool
  and+ counted = bool
  and+ each = of_list Ops.Axis_type.[ Loop; Weak; Upcast ]
  and+ step = int_range 0 1
  and+ into = int_range 0 2
  and+ from = int_range 0 2 in
  { trips; held; counted; each; step; into; from }

let loads_what_its_trip_stored m (r : renewed) =
  cover "a count in a register that places a store"
    (r.counted && r.step = 1 && r.trips > 1);
  cover "lanes" (r.each = Upcast);
  let rows = 3 in
  let first = Array.init (rows * width) (fun n -> n mod 7) in
  let last = Array.copy first in
  for i = 0 to rows - 1 do
    let own = i * width in
    for t = 0 to r.trips - 1 do
      for j = own to own + width - 1 do
        last.(j) <- (last.(j) * 3) + 1
      done;
      let place n = own + (t * r.step) + n in
      last.(place r.into) <- last.(place r.from)
    done
  done;
  let ints = Array.map (of_int Int32) in
  m.run
    (compile m (renewed ~rows ~width r))
    [ (0, ints first); (1, ints first) ]
  |> List.assoc 0
  |> equal_stored (ints last)

let reads_back_its_frame m () =
  let n = 375 in
  let numbers f = Array.init n (fun i -> of_int Dtype.Float64 (f i)) in
  let out =
    m.run (compile m (reversed_in_frame n)) [ (1, numbers (fun i -> i * i)) ]
  in
  let last = (n - 1) * (n - 1) in
  equal_stored
    (numbers (fun i -> ((n - 1 - i) * (n - 1 - i)) - last))
    (List.assoc 0 out)

let reads_a_register_where m dt =
  let out = m.run (compile m (gated_read dt)) [] in
  equal_stored
    (Array.of_list (List.map (of_int dt) [ 5; 1; 2; 0; 4; 5 ]))
    (List.assoc 0 out)

let joins_halves_of_one m dt =
  let numbers = List.map (fun n -> of_int dt n) in
  let out =
    m.run
      (compile m (halves_of_one dt))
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
let sums_where m (dt, lanes, counted) =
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
    m.run
      (compile m (sink "gated_sum" [ each out ]))
      [ (1, Array.of_list (List.map (of_int dt) x)) ]
  in
  equal_stored (Array.make lanes (of_int dt 15)) (List.assoc 0 out)

(* Compilation *)

let prints_its_listing m () =
  let k =
    sink "printed" [ Ops.store (at (buffer 0 1 Int32) (Ops.int 0)) (i32 7) ]
  in
  let prg =
    Setting.context
      [ B (Setting.debug, 4) ]
      (fun () -> Codegen.to_program k (m.renderer ()))
  in
  Windtrap.contains ~sub:(listing prg) (output ())

(* A float over a power of two has the program of its product by the
   reciprocal. *)
let divides_by_products m dt =
  let binary op c =
    let x = at (buffer 1 1 dt) (Ops.int 0) in
    let y = Ops.alu x op [ Ops.float ~dtype:dt c ] in
    let k = sink "scaled" [ Ops.store (at (buffer 0 1 dt) (Ops.int 0)) y ] in
    Uops.binary_of (compile m k)
  in
  List.iter
    (fun k ->
      let msg = Printf.sprintf "by 2^%d" k in
      equal ~msg string
        (binary Mul (Float.ldexp 1. (-k)))
        (binary Fdiv (Float.ldexp 1. k)))
    [ -3; 1; 6; 14 ]

(* Domains that compile the same kernels at once write the code that one
   writes. *)
let compiles_on_domains m () =
  ignore (m.renderer ());
  let binaries () =
    List.filteri (fun i _ -> i < 8) kernels
    |> List.map (fun k -> Uops.binary_of (compile m k.sink))
  in
  let alone = binaries () in
  let domains = List.init 4 (fun _ -> Domain.spawn binaries) in
  List.iter (fun d -> equal (list string) alone (Domain.join d)) domains

(* The doubles of a row of 8, staged in shared memory, wait at a barrier for a
   workgroup's other threads, and the host's has none. *)
let sums_staged_rows m () =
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
    (List.assoc 0 (m.run (compile m k) buffers))

let stores_converted m dt =
  let out = at (buffer 0 1 dt) (i32 0) in
  List.iter
    (fun x ->
      let k = sink "constant" [ Ops.store out (constant_of x dt) ] in
      let want =
        match Dtype.const dt (`Float x) with
        | #Dtype.value as v -> v
        | `Invalid -> fail "no value"
      in
      equal ~msg:(Printf.sprintf "%h" x) (array Dtypes.value) [| want |]
        (List.assoc 0 (m.run (compile m k) [])))
    no_integers

(* Threads whose values a large group leaves no registers for. *)
let holds_apart m (threads, held) =
  let value k = (k * 7919 mod 1009) - 500 in
  let ints n f = Array.init n (fun k -> of_int Int32 (f k)) in
  let want t =
    let own = List.init held (fun k -> value ((t * held) + k)) in
    let sum = List.fold_left ( + ) 0 own in
    List.fold_left (fun s x -> s * (x lxor sum)) sum own
  in
  let out =
    m.run
      (compile m (holding ~threads ~held))
      [ (1, ints (threads * held) value) ]
  in
  equal (array Dtypes.value) (ints threads want) (List.assoc 0 out)

(* The six sizes differ, so that an index read for another leaves other
   elements. Every place is below [room], whichever is read. *)
let numbers_its_threads m () =
  let groups = [ 3; 5; 2 ] and threads = [ 7; 4; 6 ] and room = 8192 in
  let count = List.fold_left ( * ) 1 (groups @ threads) in
  let out = m.run (compile m (numbering ~groups ~threads ~room)) [] in
  let number k = of_int Int32 (if k < count then k + 1 else 0) in
  equal (array Dtypes.value) (Array.init room number) (List.assoc 0 out)

let refuses_to_call m (_, k, why) =
  raises_match (Exn.invalid_arg ~sub:("can't " ^ why)) (fun () -> compile m k)

let kernels m =
  [
    cases "a float constant of an integer type is stored as its integer"
      ~id:Dtype.name
      Dtype.[ Int8; Uint16; Int32; Uint64 ]
      (stores_converted m);
    cases "a vector is read and written in its buffer alone"
      ~id:(fun (dt, n) -> Format.asprintf "%d %a" n Dtype.pp dt)
      (List.concat_map
         (fun dt -> List.map (fun n -> (dt, n)) [ 3; 5; 6; 7; 13 ])
         every)
      (negates m);
    prop "a vector holds the lanes it is made of" ~count:300
      ~examples:(List.concat_map patterns every)
      (Gen.with_pp pp_arrangement arrangement) (fun a ->
        covers_halves a;
        gathers_its_lanes m a);
    cases "a vector ends with lanes from within a half of another"
      ~id:(Format.asprintf "%a" pp_arrangement)
      ends_within_a_half (gathers_its_lanes m);
    prop "a vector converts as its lanes do" ~count:200 ~examples:fractions
      (Gen.with_pp pp_conversion conversion)
      (converts_each_lane m);
    group "a kernel writes what the interpreter computes"
      (List.map (writes m) (kernels @ chosen @ folded));
    group "a loop writes what its trips do in turn"
      (List.map (writes ~in_order:true m) in_order);
    cases "a kernel reads and writes in its frame"
      ~id:(fun (dt, n) -> Format.asprintf "%d %a" n Dtype.pp dt)
      runs
      (moves_runs_of_its_frame m);
    test "a kernel reads the far end of its frame" (reads_back_its_frame m);
    cases "a kernel writes 3 lanes over some it read" ~id:Dtype.name overlaps
      (writes_a_run_over_itself m);
    prop "a kernel reads at indices of every integer type" ~count:150
      (Gen.with_pp pp_gather gather)
      (gathers_at_indices m);
    prop "a kernel reads at an index of 64 bits cut to 32" ~count:150
      (Gen.with_pp pp_cut_index cut_index)
      (reads_at_a_cut_index m);
    test "a kernel reads and writes at an unsigned word read with a sign"
      (indexes_by_signed_words m);
    prop "a kernel reads on from the first element where its index wraps"
      (Gen.with_pp pp_wrapped wrapped)
      (reads_past_the_last m);
    cases "a loop of as many trips as it is told"
      ~id:(fun (name, _, _) -> name)
      loopeds
      (stores_on_each_trip m [ own_trips; no_trips ]);
    cases "a loop of no trip stores nothing, by"
      ~id:(fun (name, _, _) -> name)
      tripless
      (stores_on_each_trip m [ no_trips ]);
    prop "a row stores the side that its condition chooses" ~count:150
      (Gen.with_pp pp_sides sides)
      (stores_its_side m);
    writes m summed_or_none;
    prop "a loop loads what its trip stored" ~count:150
      (Gen.with_pp pp_renewed renewals)
      (loads_what_its_trip_stored m);
    cases "a loop runs again while"
      ~id:(fun (name, _, _, _) -> name)
      countings (counts_while m);
    cases "a loop repeats at each step"
      ~id:(fun (times, n) -> Printf.sprintf "%d times at each of %d" times n)
      [ (1, 3); (1, 7); (1, 8); (1, 21); (1, 70); (3, 3); (3, 7) ]
      (counts_each_step m);
    cases "lanes sum"
      ~id:(fun (name, _, _) -> name)
      summed_in_lanes (sums_in_lanes m);
    cases "threads leave a loop after trips of their own"
      ~id:(fun (threads, held) ->
        Printf.sprintf "%d threads, %d values held" threads held)
      (List.concat_map (fun n -> [ (n, 1); (n, 300) ]) m.threads)
      (leaves_after_its_own_trips m);
    cases "what is read of shared memory outlives a store over it"
      ~id:(fun (threads, again) ->
        Printf.sprintf "%d threads, read %s" threads
          (if again then "twice" else "once"))
      (List.concat_map (fun n -> [ (n, false); (n, true) ]) m.threads)
      (keeps_what_it_read m);
    cases "threads count trips of their own"
      ~id:(fun (threads, held) ->
        Printf.sprintf "%d threads, %d values held" threads held)
      (List.concat_map (fun n -> [ (n, 1); (n, 300) ]) m.threads)
      (counts_its_own_trips m);
    cases "a loop's length keeps its 64 bits" ~id:string_of_int
      [ 0; -1; -64; -128 ] (keeps_a_long_length m);
    test "a loop counts in a register" (counts_in_a_register m);
    cases "a register is stored where a gate holds, the first step"
      ~id:string_of_bool [ true; false ]
      (stores_a_register_where m);
    cases "a register is read on each trip whose gate holds" ~id:Dtype.name
      Dtype.[ Int32; Float32 ]
      (reads_a_register_where m);
    cases "two halves of one vector stand beside each other" ~id:Dtype.name
      Dtype.[ Int32; Float32 ]
      (joins_halves_of_one m);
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
      (sums_where m);
    test "a value staged in shared memory is read back" (sums_staged_rows m);
    cases "a division by a power of two is a product" ~id:Dtype.name
      Dtype.[ Float32; Float64 ]
      (divides_by_products m);
    test "DEBUG=4 prints the listing" (prints_its_listing m);
    test "domains that compile at once write what one writes"
      (compiles_on_domains m);
    cases "raises Invalid_argument on a call with"
      ~id:(fun (wrong, _, _) -> wrong)
      uncallable (refuses_to_call m);
  ]
  @
  if List.for_all (( = ) 1) m.threads then []
  else
    [
      cases "a group's threads each hold values"
        ~id:(fun (threads, held) ->
          Printf.sprintf "%d threads, %d" threads held)
        [ (128, 300); (320, 190); (512, 200); (1024, 120) ]
        (holds_apart m);
      test "a thread finds its indices and its group's" (numbers_its_threads m);
    ]

let tests m =
  group "an operation is what the interpreter computes"
    (List.map (computes m) computations)
  :: kernels m
