open Windtrap
open Tolk

(* Kernels of one operation, compiled to x86-64 instructions and run on the
   host. *)

(* Values *)

let of_int dt n = Dtype.truncate dt (`Int (Bigint.of_int n))
let of_float dt x = Dtype.truncate dt (`Float x)
let is_float = Dtype.is_float
let floats = Dtype.[ Float16; Bfloat16; Float32; Float64 ]
let numbers = Dtype.ints @ floats
let every = Dtype.Bool :: numbers

(* The bounds of the integers that a float converts to and from. *)
let powers = [ 0x1p31; 0x1p32; 0x1p63; 0x1p64 ]

(* A signalling NaN of [dt]: no quiet bit, and the least payload. *)
let signalling dt =
  let w = Dtype.bitsize dt in
  let uint = List.find (fun u -> Dtype.bitsize u = w) Dtype.uints in
  let infinity = Dtype.to_bits dt (of_float dt infinity) in
  Dtype.bitcast uint dt (`Int (Bigint.add infinity Bigint.one))

let least_normal dt =
  match dt with
  | Dtype.Float16 -> 0x1p-14
  | Float64 -> 0x1p-1022
  | _ -> 0x1p-126

let edges dt : Dtype.value list =
  if Dtype.is_bool dt then [ `Bool false; `Bool true ]
  else if is_float dt then
    let small = least_normal dt in
    let finite =
      [ 0.; 0.5; 1.; 1.5; 2.5; 3.1; 1e-3; small; small /. 2.; 65504.; 65520. ]
      @ powers
    in
    let positive = List.map (of_float dt) (finite @ [ infinity; nan ]) in
    let negative = List.map (fun x -> of_float dt (-.x)) finite in
    (signalling dt :: Dtype.max dt :: Dtype.min dt :: positive)
    @ (of_float dt neg_infinity :: negative)
  else
    let near v d = Dtype.truncate dt Dtype.Value.(v + of_int d) in
    List.map (of_int dt) [ 0; 1; 2; 3; 7; 100; -1; -2; -7 ]
    @ Dtype.[ min dt; near (min dt) 1; near (max dt) (-1); max dt ]

let counts dt =
  let w = Dtype.bitsize dt in
  List.map (of_int dt)
    (List.sort_uniq compare [ 0; 1; 3; w - 1; w; w + 1; 100 ])

(* Computations *)

(* What a kernel computes of one element of each of its sources, which are drawn
   among [values] and beyond if [any]. *)
type source = { dt : Dtype.t; values : Dtype.value list; any : bool }

type computation = {
  name : string;
  sources : source list;
  build : Ops.t list -> Ops.t;
}

let source dt = { dt; values = edges dt; any = true }

let computation ?(named = "") op dts build =
  let types = List.map (Format.asprintf "%a" Dtype.pp) dts in
  let name = String.concat " " ((Op.name op ^ named) :: types) in
  { name; sources = List.map source dts; build }

let alu ?named op dts =
  computation ?named op dts (fun xs -> Ops.alu (List.hd xs) op (List.tl xs))

(* An operation whose second operand is a constant. *)
let by_constant op n dt =
  computation ~named:(Printf.sprintf " by %d" n) op [ dt ] (fun xs ->
      Ops.alu (List.hd xs) op
        [ Shape.const_like (List.hd xs) (of_int dt n :> Dtype.const) ])

(* Powers of two, their neighbours and their negatives, near the top of [dt] and
   of its half. *)
let divisors dt =
  let w = Dtype.bitsize dt in
  let power = Bigint.shift_left Bigint.one in
  let beside n =
    Bigint.[ n; sub n one; add n one ]
    @ if Dtype.is_unsigned dt then [] else [ Bigint.neg n ]
  in
  List.concat_map (fun k -> beside (power k)) [ w / 2; w - 2 ]

let by_divisor op dt n =
  computation
    ~named:(" by " ^ Bigint.to_string n)
    op [ dt ]
    (fun xs ->
      Ops.alu (List.hd xs) op [ Shape.const_like (List.hd xs) (`Int n) ])

let bits_of dt =
  let w = Dtype.bitsize dt in
  List.find (fun u -> Dtype.bitsize u = w) Dtype.uints

let shift op dt =
  let c = alu op [ dt; dt ] in
  let by = { dt; values = counts dt; any = false } in
  { c with sources = [ source dt; by ] }

(* Of a float, the values the integers of [into] hold: the others' conversion is
   undefined. *)
let convertible into from_ =
  if Dtype.is_bool into || not (is_float from_ && not (is_float into)) then
    source from_
  else
    let low = Dtype.Value.to_float (Dtype.min into)
    and high = Dtype.Value.to_float (Dtype.max into) in
    let fits v =
      let x = Float.trunc (Dtype.Value.to_float v) in
      x >= low && x <= high
      && x < Float.ldexp 1. 64
      && not (Dtype.bitsize into = 64 && x >= high)
    in
    { (source from_) with values = List.filter fits (edges from_); any = false }

let cast into from_ =
  let c =
    computation ~named:(Format.asprintf " to %a of" Dtype.pp into)
      Cast [ from_ ] (fun xs -> Ops.cast (List.hd xs) into)
  in
  { c with sources = [ convertible into from_ ] }

let bitcast into from_ =
  computation ~named:(Format.asprintf " to %a of" Dtype.pp into)
    Bitcast [ from_ ] (fun xs -> Ops.bitcast (List.hd xs) into)

(* The bits of what an operation that moves values gives, a NaN's included. *)
let moved_bits c dt =
  {
    c with
    name = "the bits of " ^ c.name;
    build = (fun xs -> Ops.bitcast (c.build xs) (bits_of dt));
  }

let select dt = alu Where [ Dtype.Bool; dt; dt ]

(* A selection by a comparison of other numbers. *)
let select_by op by dt =
  computation
    ~named:(Printf.sprintf " by %s of" (Op.name op))
    Where [ by; by; dt; dt ]
    (function
      | [ a; b; x; y ] -> Ops.where (Ops.alu a op [ b ]) x y | _ -> assert false)

(* The lesser or the greater of two numbers, as a selection by [x < y]: [y] of a
   NaN and of two zeros, or [x]. *)
let least_or_most ~least dt =
  let build = function
    | [ x; y ] ->
        let below = Ops.lt x y in
        if least then Ops.where below x y else Ops.where below y x
    | _ -> assert false
  in
  computation
    ~named:(if least then " least of" else " most of")
    Where [ dt; dt ] build

let like x n = Shape.const_like x (of_int (Ops.dtype x) n :> Dtype.const)

(* [x], and zero where it is at most [y], or where it is not if [denied]. *)
let zero_at_most ~denied dt =
  let build = function
    | [ x; y ] ->
        let at_most = Ops.bitwise_or (Ops.lt x y) (Ops.eq x y) in
        let ordered = Ops.eq x x in
        let gate =
          if denied then
            Ops.bitwise_and ordered (Ops.eq at_most (like at_most 0))
          else at_most
        in
        Ops.where gate (like x 0) x
    | _ -> assert false
  in
  computation
    ~named:(if denied then " zero unless at most" else " zero where at most")
    Where [ dt; dt ] build

(* A selection of which one or both values are the constants [a] and [b]. *)
let select_constants (a, b) dt =
  let named =
    let pp = Option.fold ~none:"x" ~some:string_of_int in
    Printf.sprintf " %s or %s by %s of" (pp a) (pp b) (Op.name Cmplt)
  in
  let build = function
    | [ x; y; by ] ->
        let of_ x = Option.fold ~none:x ~some:(like x) in
        Ops.where (Ops.lt by (like by 1)) (of_ x a) (of_ y b)
    | _ -> assert false
  in
  computation ~named Where [ dt; dt; Dtype.Float32 ] build

(* The bits of [x] moved left by [n], those that leave coming in on the
   right. *)
let rotation op n dt =
  computation ~named:(Printf.sprintf " rotating by %d" n) op [ dt ] (fun xs ->
      let x = List.hd xs in
      let right = Dtype.bitsize dt - n in
      Ops.alu (Ops.alu x Shl [ like x n ]) op [ Ops.alu x Shr [ like x right ] ])

(* A product plus a constant, of two values or of one and a constant. *)
let plus_constant dt =
  computation ~named:" plus 3" Mulacc [ dt; dt ] (fun xs ->
      Ops.alu (List.hd xs) Mulacc (List.tl xs @ [ like (List.hd xs) 3 ]))

let line dt =
  computation ~named:" by 5 plus 3" Mulacc [ dt ] (fun xs ->
      let x = List.hd xs in
      Ops.alu x Mulacc [ like x 5; like x 3 ])

(* [x] without its bits from [n] on. *)
let low n x =
  let mask = `Int Bigint.(sub (shift_left one n) one) in
  Ops.alu x And [ Shape.const_like x mask ]

(* An integer that has [n] bits alone, as a float. *)
let cast_of_low n into dt =
  computation ~named:(Format.asprintf " to %a of %d bits of" Dtype.pp into n)
    Cast [ dt ] (fun xs -> Ops.cast (low n (List.hd xs)) into)

(* A product of which one or both factors have 32 bits. *)
let product_of_low ~both dt =
  let named = if both then " of 32 bits of both" else " of 32 bits of" in
  computation ~named Mul [ dt; dt ] (function
    | [ x; y ] -> Ops.mul (low 32 x) (if both then low 32 y else y)
    | _ -> assert false)

let computations =
  let on dts f = List.map f dts in
  let binary op dts = on dts (fun dt -> alu op [ dt; dt ]) in
  let ints = Dtype.ints and fast = Dtype.[ Float32; Float64 ] in
  let whole = Dtype.Bool :: ints in
  let whole_or_fast = whole @ fast and wide = Dtype.[ Int64; Uint64 ] in
  List.concat
    [
      List.concat_map (fun op -> binary op numbers) [ Add; Sub; Mul ];
      binary Fdiv floats;
      List.concat_map (fun op -> binary op ints) [ Truncdiv; Truncmod ];
      List.concat_map (fun op -> binary op whole) [ And; Or; Xor ];
      List.concat_map (fun op -> binary op every) [ Cmplt; Cmpeq; Cmpne ];
      List.concat_map (fun op -> on ints (shift op)) [ Shl; Shr ];
      List.concat_map
        (fun op -> on ints (by_constant op 3))
        [
          Add;
          Sub;
          Mul;
          Truncdiv;
          Truncmod;
          And;
          Or;
          Xor;
          Shl;
          Shr;
          Cmplt;
          Cmpeq;
        ];
      List.concat_map
        (fun op ->
          List.concat_map (fun dt -> on (divisors dt) (by_divisor op dt)) ints)
        [ Truncdiv; Truncmod ];
      on numbers (fun dt -> alu Neg [ dt ]);
      on floats (fun dt -> alu Trunc [ dt ]);
      on floats (fun dt -> alu Sqrt [ dt ]);
      on (ints @ fast) (fun dt -> alu Mulacc [ dt; dt; dt ]);
      on every select;
      on floats (fun dt -> moved_bits (select dt) dt);
      on floats (fun dt -> moved_bits (alu Neg [ dt ]) dt);
      List.concat_map
        (fun by -> on every (select_by Cmplt by))
        Dtype.[ Int8; Int32; Uint64; Float32; Float64 ];
      on floats (select_by Cmpeq Int32);
      on floats (select_by Cmpne Uint16);
      List.concat_map (fun into -> on every (cast into)) every;
      List.concat_map
        (fun least ->
          on fast (fun dt -> moved_bits (least_or_most ~least dt) dt))
        [ true; false ];
      List.concat_map
        (fun denied ->
          on fast (fun dt -> moved_bits (zero_at_most ~denied dt) dt))
        [ true; false ];
      List.concat_map
        (fun constants -> on whole_or_fast (select_constants constants))
        [ (Some 0, None); (None, Some 0); (Some 3, Some 5) ];
      List.concat_map
        (fun n ->
          List.concat_map
            (fun op -> on Dtype.uints (rotation op n))
            Op.[ Add; Or ])
        [ 1; 7 ];
      on fast plus_constant;
      on fast line;
      List.concat_map
        (fun n ->
          List.concat_map (fun into -> on wide (cast_of_low n into)) floats)
        [ 20; 31; 32; 52; 53 ];
      List.concat_map
        (fun both -> on wide (product_of_low ~both))
        [ true; false ];
      on floats (fun dt -> bitcast (bits_of dt) dt);
      on floats (fun dt -> bitcast dt (bits_of dt));
    ]

(* Kernels *)

let compile k =
  let r = Run.x86 () in
  Codegen.compile (Codegen.linearize k r) r

let listing prg =
  match Ops.arg (Ops.nth prg 2) with
  | Ops.String s -> s
  | _ -> fail "a program has no listing"

let range ?(axis = 0) n = Ops.range ~axis_type:Weak (Int n) [ axis ]
let buffer slot n dt = Shape.placeholder ~slot [ n ] dt
let at buf i = Ops.index buf [ i ]

let upcast axis amount =
  Opt.Split { axis; amount; target = Upcast; top = false }

let sink ?(opts = []) name effects =
  Ops.sink ~kernel:(Ops.kernel_info ~name ~opts_to_apply:opts ()) effects

let i32 n = Ops.int ~dtype:Int32 n
let bools = List.map Run.stored
let contents = Testable.contramap Fun.id (list Dtypes.value)

let equal_stored ?msg want out =
  let stored a = bools (Array.to_list a) in
  equal ?msg contents (stored want) (stored out)

(* One operation *)

let elements = 384
let widths = [ 1; 2; 3; 4; 8; 16; 32 ]

let one c width =
  let i = range elements in
  let source k s = at (buffer (k + 1) elements s.dt) i in
  let x = c.build (List.mapi source c.sources) in
  let opts =
    if width = 1 then []
    else if width <= 16 then [ upcast 0 width ]
    else [ upcast 0 16; upcast 0 (width / 16) ]
  in
  sink ~opts "one"
    [ Ops.end_ (Ops.store (at (buffer 0 elements (Ops.dtype x)) i) x) [ i ] ]

let program =
  let made = Hashtbl.create 512 in
  fun c width ->
    match Hashtbl.find_opt made (c.name, width) with
    | Some prg -> prg
    | None ->
        let prg = compile (one c width) in
        Hashtbl.replace made (c.name, width) prg;
        prg

(* The value of [c] on one element of each source. *)
let value_of c =
  let parameter k s = Shape.param ~addrspace:Alu k s.dt in
  let u = c.build (List.mapi parameter c.sources) in
  fun xs ->
    match Interpreter.eval ~params:(List.mapi (fun k x -> (k, x)) xs) u with
    | #Dtype.value as v -> v
    | `Invalid -> fail "no value"

(* Every tuple of edges, then others. *)
let inputs c =
  let sources = List.map (fun s -> (s, Array.of_list s.values)) c.sources in
  let paired =
    let stride = ref 1 in
    List.map
      (fun (_, edges) ->
        let n = Array.length edges and by = !stride in
        stride := by * n;
        Array.init elements (fun j -> edges.(j / by mod n)))
      sources
  in
  let lane (s, edges) =
    let edge = Gen.of_list (Array.to_list edges) in
    let drawn =
      if s.any then Gen.frequency [ (1, edge); (1, Dtypes.value_of s.dt) ]
      else edge
    in
    Gen.array ~size:(Gen.constant elements) drawn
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

let computes c =
  let paired, others = inputs c and value = value_of c in
  prop c.name ~count:2 ~examples:[ paired ] others (fun inputs ->
      let want =
        Array.init elements (fun j -> value (List.map (fun a -> a.(j)) inputs))
      in
      let buffers = List.mapi (fun k a -> (k + 1, a)) inputs in
      List.iter
        (fun width ->
          let out = Run.on_host (program c width) buffers in
          let msg = Printf.sprintf "in %d lanes" width in
          equal_stored ~msg want (List.assoc 0 out))
        widths)

(* Lanes *)

(* A lane of a vector to make: one of the first or the second of two vectors
   that each fill a register, or a constant. *)
type lane = First of int | Second of int | Constant of int

(* A kernel that keeps the two vectors [whole] too loads them so. *)
type arrangement = { dt : Dtype.t; lanes : lane list; whole : bool }

let held dt = 32 / Dtype.itemsize dt

(* The [n] elements of a buffer of [dt], as one address. *)
let elements slot dt n = Ops.v Shrink ~src:[ buffer slot n dt; i32 0; i32 n ]

let pp_arrangement ppf a =
  let lane ppf = function
    | First k -> Format.fprintf ppf "a.%d" k
    | Second k -> Format.fprintf ppf "b.%d" k
    | Constant n -> Format.fprintf ppf "%d" n
  in
  Format.fprintf ppf "%a, %s:" Dtype.pp a.dt
    (if a.whole then "loaded whole" else "loaded apart");
  List.iter (Format.fprintf ppf " %a" lane) a.lanes

(* The ways a vector is made of others that kernels have: a run, one lane in
   each, two vectors' lanes in turn, and the halves or pairs of two. *)
let patterns dt =
  let n = held dt in
  let lanes n f = { dt; lanes = List.init n f; whole = true } in
  let in_turn from i =
    let k = from + (i / 2) in
    if i mod 2 = 0 then First k else Second k
  in
  let within i = i / (16 / Dtype.itemsize dt) * (16 / Dtype.itemsize dt) in
  let half = n / 2 in
  let apart from i =
    (* in each 16 bytes alike *)
    in_turn (from + within i - (within i / 2)) i
  in
  [
    lanes n (fun i -> First i);
    lanes n (fun _ -> First 0);
    lanes n (fun _ -> First (n - 1));
    lanes n (fun i -> First (n - 1 - i));
    lanes n (fun i ->
        First (within i + ((within n - 1 - i + within i) mod half)));
    lanes half (fun i -> First (half + i));
    lanes half (in_turn 0);
    lanes half (in_turn (half / 2));
    lanes half (fun i -> if 2 * i < half then First i else Second i);
    lanes n (apart 0);
    lanes n (apart (half / 2));
    lanes n (fun i ->
        let k = i - within i in
        if 2 * k < half then First (within i + ((k + 1) mod half))
        else Second (within i + k));
    lanes n (fun i -> if i mod 2 = 0 then First i else Constant i);
    lanes n (fun i -> Constant i);
    { (lanes n (fun _ -> First 0)) with whole = false };
    { (lanes half (fun _ -> First 0)) with whole = false };
  ]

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

(* The vector is read whole by an operation: a store of it would be cut into
   registers' lengths. *)
let negated a x =
  if Dtype.is_bool a.dt then Ops.alu x Cmpne [ Shape.const_like x (`Bool true) ]
  else Ops.alu x Neg []

let gathers a =
  let n = held a.dt in
  let elements slot n = elements slot a.dt n in
  let first = Ops.load (elements 1 n) []
  and second = Ops.load (elements 2 n) [] in
  let lane = function
    | First k -> Ops.index first [ i32 k ]
    | Second k -> Ops.index second [ i32 k ]
    | Constant c -> Ops.const ~dtype:a.dt (of_int a.dt c :> Dtype.const)
  in
  let out = elements 0 (List.length a.lanes) in
  let copies =
    [ Ops.store (elements 3 n) first; Ops.store (elements 4 n) second ]
  in
  sink "gathers"
    (Ops.store out (negated a (Shape.stack (List.map lane a.lanes)))
    :: (if a.whole then copies else []))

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

(* Kernels of more *)

type kernel = {
  name : string;
  sink : Ops.t;
  sizes : (int * Dtype.t * int) list;
}

(* The product of matrices of [rows] x [inner] and [inner] x [columns], [height]
   rows and [width] columns at a time. *)
let product ~height ~width =
  let rows = 2 * height and columns = 2 * width and inner = 9 in
  let i = range rows
  and j = range ~axis:1 columns
  and k = range ~axis:2 inner in
  let a = buffer 1 (rows * inner) Float32
  and b = buffer 2 (inner * columns) Float32
  and out = buffer 0 (rows * columns) Float32 in
  let open Ops.O in
  let term = at a ((i * int inner) + k) * at b ((k * int columns) + j) in
  let sum = Ops.reduce term Op.Add [ k ] in
  {
    name = Printf.sprintf "a product by tiles of %d x %d" height width;
    sink =
      sink
        ~opts:[ upcast 1 width; upcast 0 height ]
        "product"
        [ Ops.end_ (Ops.store (at out ((i * int columns) + j)) sum) [ i; j ] ];
    sizes =
      Stdlib.[ (1, Dtype.Float32, rows * inner); (2, Float32, inner * columns) ];
  }

(* A sum of 32 bits, read as 64. *)
let widened =
  let k = range 9 in
  let sum = Ops.reduce (at (buffer 1 9 Uint32) k) Op.Add [ k ] in
  {
    name = "a sum of uint32 as a uint64";
    sink =
      sink "widened"
        [ Ops.store (at (buffer 0 1 Uint64) (Ops.int 0)) (Ops.cast sum Uint64) ];
    sizes = [ (1, Dtype.Uint32, 9) ];
  }

(* Stores of [n] values times their sum, which hold all of them at once. *)
let held_at_once dt ~lanes n =
  let i = range lanes and x = buffer 1 (n * lanes) dt in
  let out = buffer 0 (n * lanes) dt in
  let place k = Ops.add (Ops.int (k * lanes)) i in
  let xs = List.init n (fun k -> at x (place k)) in
  let sum = List.fold_left Ops.add (List.hd xs) (List.tl xs) in
  let store k x = Ops.store (at out (place k)) (Ops.mul x sum) in
  {
    name = Format.asprintf "%d values of %d %a held at once" n lanes Dtype.pp dt;
    sink =
      sink
        ~opts:(if lanes = 1 then [] else [ upcast 0 lanes ])
        "held"
        [ Ops.end_ (Ops.group (List.mapi store xs)) [ i ] ];
    sizes = [ (1, dt, n * lanes) ];
  }

(* An element read and written only where its index is inside. *)
let gated dt ~lanes =
  let n = 24 in
  let i = range n in
  let open Ops.O in
  let before = i < Ops.int 17 in
  let read = at (buffer 1 17 dt) (Shape.valid i before) in
  let kept = at (buffer 2 17 dt) (Shape.valid i before) in
  let one = Shape.const_like read (of_int dt 1 :> Dtype.const) in
  let opts = if lanes = 1 then [] else [ upcast 0 lanes ] in
  {
    name = Format.asprintf "accesses of %a gated, by %d" Dtype.pp dt lanes;
    sink =
      sink ~opts "gated"
        [
          Ops.end_
            (Ops.group
               [
                 Ops.store (at (buffer 0 n dt) i) (Ops.add read one);
                 Ops.store kept (Ops.add read read);
               ])
            [ i ];
        ];
    sizes = [ (1, dt, 17); (2, dt, 17) ];
  }

(* Each element of a column, written over with twice its value or, if the order
   is stated, with 7 after it was read, and the value read spread over a row of
   8. *)
let spread dt ~stated =
  let n = 4 in
  let i = range n and j = range ~axis:1 8 in
  let p = buffer 1 n dt in
  let x = Ops.load (at p i) [] in
  let write =
    if stated then
      Ops.store
        (at (Ops.after p [ x ]) i)
        (Ops.const ~dtype:dt (of_int dt 7 :> Dtype.const))
    else Ops.store (at p i) (Ops.add x x)
  in
  let place = Ops.O.((i * Ops.int 8) + j) in
  let row = Ops.end_ (Ops.store (at (buffer 0 (8 * n) dt) place) x) [ j ] in
  {
    name =
      Format.asprintf "an element of %a spread and written over%s" Dtype.pp dt
        (if stated then ", in a stated order" else "");
    sink =
      sink
        ~opts:[ upcast 1 8 ]
        "spread"
        [ Ops.end_ (Ops.group [ write; row ]) [ i ] ];
    sizes = [ (1, dt, n) ];
  }

(* The sums of the columns of a matrix, every column at a time and [terms] rows
   at once, or every row if 0: vectors of no power of two lanes. *)
let column_sums dt ~rows ~columns ~terms =
  let i = range rows and j = range ~axis:1 columns in
  let x = buffer 1 (rows * columns) dt in
  let term = at x Ops.O.((i * Ops.int columns) + j) in
  let sum = Ops.reduce term Op.Add [ i ] in
  {
    name = Format.asprintf "sums of %d rows of %d %a" rows columns Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 0 columns; upcast 1 terms ]
        "column_sums"
        [ Ops.end_ (Ops.store (at (buffer 0 columns dt) j) sum) [ j ] ];
    sizes = [ (1, dt, rows * columns) ];
  }

(* The product of two matrices of 8 rows, both stored along the sum, whose terms
   are added at once. Each vector of outputs reads columns of the rows, loaded
   at constants. *)
let product_of_rows =
  let n = 8 in
  let size = n * n in
  let i = range n and j = range ~axis:1 n and k = range ~axis:2 n in
  let a = buffer 1 size Float64 and b = buffer 2 size Float64 in
  let open Ops.O in
  let along r = (r * int n) + k in
  let sum = Ops.reduce (at a (along i) * at b (along j)) Op.Add [ k ] in
  {
    name = "a product of rows";
    sink =
      sink
        ~opts:[ upcast 1 4; upcast 0 n; upcast 3 0 ]
        "product_of_rows"
        [
          Ops.end_
            (Ops.store (at (buffer 0 size Float64) ((i * int n) + j)) sum)
            [ i; j ];
        ];
    sizes = [ (1, Dtype.Float64, size); (2, Float64, size) ];
  }

(* A selection of 4 int32 by lanes of two vectors of comparisons, of [dt] and of
   [dt'], each as many as a register holds. *)
let by_comparisons dt dt' lanes =
  let values slot dt = Ops.load (elements slot dt (held dt)) [] in
  let every n dt v =
    Shape.stack
      (List.init n (fun _ -> Ops.const ~dtype:dt (of_int dt v :> Dtype.const)))
  in
  let compared slot dt = Ops.lt (values slot dt) (every (held dt) dt 1) in
  let first = compared 1 dt and second = compared 2 dt' in
  let lane = function
    | First k -> Ops.index first [ i32 k ]
    | Second k -> Ops.index second [ i32 k ]
    | Constant n -> Ops.const (`Bool (n > 0))
  in
  let n = List.length lanes in
  let x = Ops.load (elements 3 Int32 n) [] in
  let picked =
    Ops.where (Shape.stack (List.map lane lanes)) x (every n Int32 0)
  in
  {
    name =
      Format.asprintf "a selection by comparisons of %a and %a" Dtype.pp dt
        Dtype.pp dt';
    sink = sink "by_comparisons" [ Ops.store (elements 0 Int32 n) picked ];
    sizes = [ (1, dt, held dt); (2, dt', held dt'); (3, Int32, n) ];
  }

(* The elements of [dt] below 1 where one float64 is, 0 elsewhere. *)
let by_a_lone_comparison dt =
  let n = 16 in
  let i = range n in
  let x = at (buffer 1 n dt) i and y = at (buffer 2 1 Float64) (Ops.int 0) in
  let held = Ops.alu (Ops.lt x (like x 1)) And [ Ops.lt y (like y 1) ] in
  {
    name = Format.asprintf "%a by a comparison of one float64" Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 0 8 ]
        "by_a_lone_comparison"
        [
          Ops.end_
            (Ops.store (at (buffer 0 n dt) i) (Ops.where held x (like x 0)))
            [ i ];
        ];
    sizes = [ (1, dt, n); (2, Dtype.Float64, 1) ];
  }

(* Vectors of 8, each lane of which is an element loaded alone, [stride] apart,
   and written over with 7 once they all are if [stored]. *)
let gathered ?(stored = false) dt ~stride =
  let n = 8 in
  let i = range 3 and x = buffer 1 (3 * n * stride) dt in
  let place k =
    let first = Ops.mul i (Ops.int (n * stride)) in
    Ops.add first (Ops.int (k * stride))
  in
  let lanes = List.init n (fun k -> Ops.load (at x (place k)) []) in
  let out =
    Ops.v Shrink ~src:[ buffer 0 (3 * n) dt; Ops.mul i (Ops.int n); i32 n ]
  in
  let over k =
    let seven = Ops.const ~dtype:dt (of_int dt 7 :> Dtype.const) in
    Ops.store (at (Ops.after x lanes) (place k)) seven
  in
  let stores = if stored then List.init n over else [] in
  {
    name =
      Format.asprintf "every %d of %a gathered%s" stride Dtype.pp dt
        (if stored then ", then written over" else "");
    sink =
      sink "gathered"
        [
          Ops.end_
            (Ops.group (stores @ [ Ops.store out (Shape.stack lanes) ]))
            [ i ];
        ];
    sizes = [ (1, dt, 3 * n * stride) ];
  }

(* Each lane of a vector of 8, repeated and added to it, where the vector's
   buffer is written over in the kernel if [stored]. *)
let repeated dt ~stored =
  let n = 8 in
  let x = Ops.load (elements 1 dt n) [] in
  let row k = Shape.stack (List.init n (fun _ -> Ops.index x [ i32 k ])) in
  let sum = List.fold_left Ops.add x (List.init n row) in
  let copy = Ops.store (elements 0 dt n) sum in
  let over =
    let at =
      Ops.v Shrink ~src:[ Ops.after (buffer 1 n dt) [ copy ]; i32 0; i32 n ]
    in
    Ops.store at (Ops.add x x)
  in
  {
    name =
      Format.asprintf "lanes of %a repeated%s" Dtype.pp dt
        (if stored then ", and written over" else "");
    sink = sink "repeated" (if stored then [ over ] else [ copy ]);
    sizes = [ (1, dt, n) ];
  }

(* A loop whose trips are 3 where a float is below 1, and 5 elsewhere, each
   adding one. *)
let trips_by_a_float =
  let x = at (buffer 1 1 Float32) (Ops.int 0) in
  let trips = Ops.where (Ops.lt x (like x 1)) (i32 3) (i32 5) in
  let i = Ops.range ~axis_type:Loop ~dtype:Int32 (Sym trips) [ 0 ] in
  {
    name = "a loop whose trips a comparison of floats gives";
    sink =
      sink "trips"
        [
          Ops.end_
            (Ops.store (at (buffer 0 5 Int32) i) (Ops.add i (i32 1)))
            [ i ];
        ];
    sizes = [ (1, Dtype.Float32, 1) ];
  }

(* A constant stored in every third element. *)
let constant dt =
  let i = range 5 and x = of_int dt (-3) in
  let place = Ops.O.(i * Ops.int 3) in
  let x = Ops.const ~dtype:dt (x :> Dtype.const) in
  {
    name = Format.asprintf "a constant of %a" Dtype.pp dt;
    sink =
      sink "constant"
        [ Ops.end_ (Ops.store (at (buffer 0 15 dt) place) x) [ i ] ];
    sizes = [ (0, dt, 15) ];
  }

let kernels =
  List.concat
    [
      [ product ~height:4 ~width:16; product ~height:6 ~width:16; widened ];
      [
        held_at_once Float32 ~lanes:1 40;
        held_at_once Int64 ~lanes:1 40;
        held_at_once Float32 ~lanes:8 40;
        held_at_once Int32 ~lanes:8 20;
      ];
      List.concat_map
        (fun dt -> [ gated dt ~lanes:1; gated dt ~lanes:8 ])
        Dtype.[ Uint8; Int32; Float16; Float32; Float64 ];
      List.map constant every;
      List.concat_map
        (fun dt -> [ spread dt ~stated:false; spread dt ~stated:true ])
        Dtype.[ Float32; Float16; Float64; Int32; Uint8 ];
      [
        column_sums Float64 ~rows:5 ~columns:3 ~terms:0;
        column_sums Float64 ~rows:16 ~columns:3 ~terms:0;
        column_sums Float32 ~rows:8 ~columns:6 ~terms:4;
        product_of_rows;
      ];
      List.concat_map
        (fun dt ->
          [
            gathered dt ~stride:1;
            gathered dt ~stride:3;
            gathered dt ~stride:3 ~stored:true;
          ])
        Dtype.[ Int8; Uint8; Int16; Int32; Float16; Float32 ];
      List.map by_a_lone_comparison Dtype.[ Float32; Float64; Int16; Uint8 ];
      List.concat_map
        (fun dt -> [ repeated dt ~stored:false; repeated dt ~stored:true ])
        Dtype.[ Float32; Float64; Float16; Int32 ];
      [ trips_by_a_float ];
      [
        by_comparisons Float64 Float32 [ First 0; First 3; Second 6; Second 7 ];
        by_comparisons Float32 Float64 [ First 6; First 7; Second 0; Second 3 ];
        by_comparisons Int64 Int16 [ First 0; First 3; Second 14; Second 15 ];
        by_comparisons Uint8 Int32 [ First 30; First 31; Second 6; Second 7 ];
      ];
    ]

(* Kernels whose lanes {!Heuristic} chooses. *)

let unoptimized name effects =
  Ops.sink ~kernel:(Ops.kernel_info ~name ()) effects

(* A sum of products of each element by itself and constants, which has many
   operations for each step of its longest chain. *)
let polynomials dt n =
  let i = range n in
  let x = at (buffer 1 n dt) i in
  let power k = Ops.mul (Ops.add x (like x k)) (Ops.add x (like x (k + 1))) in
  let rec sum = function
    | [ x ] -> x
    | xs ->
        let half = List.length xs / 2 in
        Ops.add (sum (List.take half xs)) (sum (List.drop half xs))
  in
  let value = sum (List.init 16 power) in
  {
    name = Format.asprintf "sums of 16 products of %d %a" n Dtype.pp dt;
    sink =
      unoptimized "polynomials"
        [ Ops.end_ (Ops.store (at (buffer 0 n dt) i) value) [ i ] ];
    sizes = [ (1, dt, n) ];
  }

(* Each place of [n], plus 7, as [dt]. *)
let places dt n =
  let i = range n in
  let place = Ops.cast (Ops.add i (Ops.int 7)) dt in
  {
    name = Format.asprintf "%d places as %a" n Dtype.pp dt;
    sink =
      unoptimized "places"
        [ Ops.end_ (Ops.store (at (buffer 0 n dt) i) place) [ i ] ];
    sizes = [];
  }

(* Each element, replaced by the sum of its square and 1. *)
let squared_in_place dt n =
  let i = range n in
  let x = buffer 0 n dt in
  let value = Ops.add (Ops.mul (at x i) (at x i)) (like (at x i) 1) in
  {
    name = Format.asprintf "%d %a squared in place" n Dtype.pp dt;
    sink = unoptimized "squared" [ Ops.end_ (Ops.store (at x i) value) [ i ] ];
    sizes = [ (0, dt, n) ];
  }

(* Two buffers that take each other's elements, plus 1, in one loop or, if
   [apart], in two of one range. *)
let swapped ~apart dt n =
  let i = range n in
  let x = buffer 0 n dt and y = buffer 1 n dt in
  let a = Ops.load (at x i) [] and b = Ops.load (at y i) [] in
  let store buf v =
    let buf = Ops.after buf [ a; b ] in
    Ops.store (at buf i) (Ops.add v (like v 1))
  in
  let stores = [ store x b; store y a ] in
  {
    name =
      Format.asprintf "%d %a swapped%s" n Dtype.pp dt
        (if apart then ", stored apart" else "");
    sink =
      unoptimized "swapped"
        (if apart then List.map (fun s -> Ops.end_ s [ i ]) stores
         else [ Ops.end_ (Ops.group stores) [ i ] ]);
    sizes = [ (0, dt, n); (1, dt, n) ];
  }

(* Each row of a matrix, plus one element of a column. *)
let rows_plus_column dt rows n =
  let i = range rows and j = range ~axis:1 n in
  let place = Ops.O.((i * Ops.int n) + j) in
  let sum =
    Ops.add (at (buffer 1 (rows * n) dt) place) (at (buffer 2 rows dt) i)
  in
  {
    name = Format.asprintf "%d rows of %d %a plus a column" rows n Dtype.pp dt;
    sink =
      unoptimized "rows_plus_column"
        [
          Ops.end_ (Ops.store (at (buffer 0 (rows * n) dt) place) sum) [ i; j ];
        ];
    sizes = [ (1, dt, rows * n); (2, dt, rows) ];
  }

let chosen =
  List.concat_map
    (fun n ->
      [
        polynomials Float32 n;
        polynomials Int16 n;
        places Float32 n;
        places Uint64 n;
        places Uint8 n;
        squared_in_place Float32 n;
        swapped ~apart:false Float64 n;
        swapped ~apart:true Int16 n;
      ])
    [ 1; 7; 8; 9; 35; 64; 67; 129; 137; 1027 ]
  @ [ rows_plus_column Float32 5 67; rows_plus_column Uint8 3 137 ]

let contains sub s =
  let n = String.length sub in
  let rec from i =
    i + n <= String.length s && (String.sub s i n = sub || from (i + 1))
  in
  from 0

let computes_vectors k =
  let s = listing (compile k.sink) in
  satisfies ~claim:"adds and stores on 32 bytes" string
    (fun s ->
      (contains "vaddps  ymm" s || contains "vpaddq  ymm" s)
      && contains "vmovups ymmword ptr" s)
    s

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
      let after = List.map (fun (slot, a) -> (slot, Array.copy a)) out in
      List.iter
        (fun (slot, i, v) -> (List.assoc slot after).(i) <- Run.stored v)
        (Interpreter.writes ~buffers k.sink);
      List.iter2
        (fun (slot, want) (_, got) ->
          equal_stored ~msg:(Printf.sprintf "slot %d" slot) want got)
        after out)

(* Loops *)

(* Counts an element up from its value while [again] holds of it, once at
   least. *)
let counting (_, dt, again, _) =
  let count = buffer 0 1 dt and zero = Ops.int 0 in
  let loop = Ops.loop 0 in
  let before = at (Ops.after count [ loop ]) zero in
  let one = Shape.const_like before (of_int dt 1 :> Dtype.const) in
  let body = Ops.store (at count zero) (Ops.add before one) in
  let cond = again (at (Ops.after count [ body ]) zero) in
  sink "counting" [ Ops.backedge body ~loop ~cond ]

let countings =
  let than op n x =
    Ops.alu x op [ Shape.const_like x (`Int (Bigint.of_int n)) ]
  in
  [
    ("a signed one is less", Dtype.Int32, than Cmplt 10, [ (-5, 10); (12, 13) ]);
    ("an unsigned one is less", Uint32, than Cmplt 10, [ (0, 10); (12, 13) ]);
    ("one differs", Int64, than Cmpne 10, [ (3, 10); (9, 10) ]);
    ("one is equal", Int32, than Cmpeq 4, [ (3, 5); (7, 8) ]);
    ("a float is less", Float32, than Cmplt 10, [ (2, 10); (10, 11) ]);
  ]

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

(* What a register holds before each trip of [i] stores [i + 1] there, from 5,
   read where [i] is not 3. *)
let reads_a_register_where () =
  let i = range 6 and zero = Ops.int 0 in
  let gate = Ops.ne i (Ops.int 3) in
  let cell = Shape.placeholder ~slot:1 ~addrspace:Reg [ 1 ] Int32 in
  let cell = Ops.after cell [ Ops.store (at cell zero) (i32 5) ] in
  let held = at (Ops.after cell [ i ]) (Shape.valid zero gate) in
  let held = Ops.load held [] in
  let read = Ops.store (at (buffer 0 6 Int32) i) held in
  let next = Ops.cast (Ops.add i (Ops.int 1)) Int32 in
  let step = Ops.store (at (Ops.after cell [ held ]) zero) next in
  let out =
    Run.on_host
      (compile
         (sink "gated_read" [ Ops.end_ (Ops.group [ read; step ]) [ i ] ]))
      []
  in
  equal_stored
    (Array.of_list (List.map (of_int Int32) [ 5; 1; 2; 0; 4; 5 ]))
    (List.assoc 0 out)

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

(* Listings *)

let lines s = List.map String.trim (String.split_on_char '\n' s)

(* The lines of the loops of the listing [s] that hold no other, each from after
   its label to its jump back. *)
let innermost s =
  let jumped_to l =
    match String.split_on_char ' ' l with
    | j :: rest when String.starts_with ~prefix:"j" j ->
        Some (List.nth rest (List.length rest - 1) ^ ":")
    | _ -> None
  in
  (* [last]: the lines since the last jump back, reversed. *)
  let rec loops last = function
    | [] -> []
    | l :: rest -> (
        match jumped_to l with
        | Some label when List.mem label last ->
            List.rev (List.take_while (( <> ) label) last) :: loops [] rest
        | Some label when not (List.mem label rest) -> loops [] rest
        | _ -> loops (l :: last) rest)
  in
  loops [] (lines s)

let holds_its_tile (height, width) =
  let s = listing (compile (product ~height ~width).sink) in
  match innermost s with
  | [ body ] ->
      equal ~msg:"its accesses of the stack" (list string) []
        (List.filter (contains "[rsp") body)
  | loops -> failf "%d innermost loops in\n%s" (List.length loops) s

(* The listings below are recorded, for a target that no host changes. *)
let recorded k =
  let arch = "x86_64,x86-64-v3" in
  let r =
    X86.renderer
      { Helpers.Target.empty with device = "CPU"; renderer = "X86"; arch }
  in
  print_string (listing (Codegen.compile (Codegen.linearize k r) r));
  expect (output ())

(* A selection by a compare, a division and a conversion of scalars. *)
let scalars =
  let i = range 10 in
  let a = at (buffer 1 10 Int32) i and b = at (buffer 2 10 Int32) i in
  let least = Ops.where (Ops.lt a b) a b in
  let third = Ops.alu least Truncdiv [ i32 3 ] in
  sink "scalars"
    [
      Ops.end_
        (Ops.store (at (buffer 0 10 Float64) i) (Ops.cast third Float64))
        [ i ];
    ]

(* A loop of more trips and an element farther away than 32 bits count. *)
let far =
  let trips = 1 lsl 32 in
  let i = Ops.range ~axis_type:Loop ~dtype:Int64 (Int trips) [ 0 ] in
  let place = Ops.add i (Ops.int ~dtype:Int64 (1 lsl 31)) in
  let out = buffer 0 (2 * trips) Uint8 in
  sink "far"
    [ Ops.end_ (Ops.store (at out place) (Ops.int ~dtype:Uint8 1)) [ i ] ]

let prints_its_listing () =
  let k =
    sink "printed" [ Ops.store (at (buffer 0 1 Int32) (Ops.int 0)) (i32 7) ]
  in
  let prg =
    Setting.context
      [ B (Setting.debug, 4) ]
      (fun () -> Codegen.to_program k (Run.x86 ()))
  in
  Windtrap.contains ~sub:(listing prg) (output ())

(* Domains that compile the same kernels at once write the code that one
   writes. *)
let compiles_on_domains () =
  ignore (Run.x86 ());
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

let refuses arch =
  raises_match
    (function
      | Invalid_argument why ->
          String.includes ~affix:"x86-64-v3" why
          && String.includes ~affix:arch why
      | _ -> false)
    (fun () ->
      X86.renderer
        { Helpers.Target.empty with device = "CPU"; renderer = "X86"; arch })

(* A variable that holds a function's address. *)
let entry =
  Ops.variable ~dtype:Int64 "entry" (`Int Bigint.zero)
    (`Int (Bigint.of_int max_int))

(* The first element of [O], of [dt]. *)
let first_of dt = Ops.index (Shape.param ~shape:[ Int 1 ] 0 dt) [ Ops.int 0 ]

let effects es = Ops.sink ~kernel:(Ops.kernel_info ~opts_to_apply:[] ()) es
let calling f args = effects [ Ops.call (Ops.native f) args ]
let calls_an_address = calling Address [ entry; first_of Int32 ]

let uncallable =
  let returned =
    Ops.call (Ops.native ~returns:(Ops.Scalar Int32) Address) [ entry ]
  in
  [
    ("a symbol", calling (Symbol "f") [ first_of Int32 ]);
    ("a returned value", effects [ Ops.store (first_of Int32) returned ]);
    ("a float", calling Address [ entry; Ops.load (first_of Float32) [] ]);
    ( "a seventh argument",
      calling Address (entry :: List.init 7 (fun k -> Ops.int k)) );
    ("no address", calling Address []);
  ]

let refuses_to_call (_, k) =
  raises_match
    (Exn.invalid_arg ~sub:"X86 has no instruction for")
    (fun () -> compile k)

let programs =
  lazy
    (compile calls_an_address
    :: List.concat_map (fun c -> List.map (program c) widths) computations
    @ List.map (fun k -> compile k.sink) kernels
    @ List.map (fun c -> compile (counting c)) countings
    @ List.concat_map
        (fun dt -> List.map (fun a -> compile (gathers a)) (patterns dt))
        every)

(* No instruction names MXCSR, no address is below the stack pointer, and a
   kernel that writes a ymm register clears its upper half before it returns. *)
let leaves_the_state_it_found () =
  let check prg =
    let s = listing prg in
    equal ~msg:s (list string) []
      (List.filter
         (fun l -> contains "mxcsr" l || contains "[rsp -" l)
         (lines s));
    let last = List.filteri (fun i _ -> i < 3) (List.rev (lines s)) in
    if contains "ymm" s then
      satisfies ~msg:s ~claim:"ends with vzeroupper and ret" (list string)
        (fun last ->
          List.filter (( <> ) "") last |> List.take 2 = [ "ret"; "vzeroupper" ])
        last
  in
  List.iter check (Lazy.force programs)

let selects_every_row () =
  let selected = Hashtbl.create 512 in
  let note u =
    Option.iter (fun c -> Hashtbl.replace selected c ()) (Isa.code u)
  in
  List.iter
    (fun prg -> List.iter note (Ops.src (Ops.nth prg 1)))
    (Lazy.force programs);
  let names = List.map (fun (row : X86.row) -> row.name) X86.rows in
  equal (list string) []
    (List.filter (fun n -> not (Hashtbl.mem selected n)) names)

let () =
  let tile (h, w) = Printf.sprintf "%d x %d" h w in
  exit
  @@ run "x86 selection"
       [
         group "an operation is what the interpreter computes"
           (List.map computes computations);
         prop "a vector holds the lanes it is made of" ~count:300
           ~examples:(List.concat_map patterns every)
           (Gen.with_pp pp_arrangement arrangement)
           gathers_its_lanes;
         group "a kernel writes what the interpreter computes"
           (List.map writes (kernels @ chosen));
         cases "a kernel of any length computes vectors"
           ~id:(fun k -> k.name)
           [
             polynomials Float32 64;
             polynomials Float32 66;
             polynomials Float32 67;
             polynomials Float32 1026;
             polynomials Float32 1030;
             places Uint64 64;
             places Uint64 67;
             places Uint64 1026;
             rows_plus_column Float32 64 1027;
           ]
           computes_vectors;
         cases "a loop runs again while"
           ~id:(fun (name, _, _, _) -> name)
           countings counts_while;
         test "a loop counts in a register" counts_in_a_register;
         cases "a register is stored where a gate holds, the first step"
           ~id:string_of_bool [ true; false ] stores_a_register_where;
         test "a register is read on each trip whose gate holds"
           reads_a_register_where;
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
         cases "a tile of a product stays in registers in its innermost loop"
           ~id:tile
           [ (4, 16); (6, 16) ]
           holds_its_tile;
         test "a kernel leaves the machine's state as it found it"
           leaves_the_state_it_found;
         test "every row is selected" selects_every_row;
         group "a listing"
           [
             test "of a product by tiles of 6 x 16" (fun () ->
                 recorded (product ~height:6 ~width:16).sink
                 @@ __POS_OF__
                      {|
                           mov     rax, rsp
                           sub     rsp, 56
                           and     rsp, -32
                           mov     qword ptr [rsp + 48], rax
                           mov     qword ptr [rsp], rbx
                           mov     qword ptr [rsp + 8], rbp
                           mov     qword ptr [rsp + 16], r12
                           mov     qword ptr [rsp + 24], r13
                           mov     qword ptr [rsp + 32], r14
                           mov     qword ptr [rsp + 40], r15
                           mov     r8, rdi
                           mov     r9, qword ptr [r8]
                           mov     r10, rsi
                           mov     r11d, dword ptr [r8 + 28]
                           movsxd  r11, r11d
                           mov     rsi, rdx
                           cmp     rsi, r11
                           cmovl   r11, rsi
                           sub     r11d, r10d
                           mov     esi, 0
                           vmovd   xmm0, esi
                           mov     rsi, qword ptr [r8 + 8]
                           mov     r8, qword ptr [r8 + 16]
                           mov     edi, 0
                           cmp     edi, r11d
                           jge     .L0
                   .L1:
                           mov     rcx, r10
                           add     ecx, edi
                           imul    ebx, ecx, 192
                           imul    ecx, ecx, 54
                           mov     ebp, 0
                   .L2:
                           mov     r12, rbp
                           shl     r12d, 4
                           vmovups ymm1, ymm0
                           vmovups ymm2, ymm0
                           vmovups ymm3, ymm0
                           vmovups ymm4, ymm0
                           vmovups ymm5, ymm0
                           vmovups ymm6, ymm0
                           vmovups ymm7, ymm0
                           vmovups ymm8, ymm0
                           vmovups ymm9, ymm0
                           vmovups ymm10, ymm0
                           vmovups ymm11, ymm0
                           vmovups ymm12, ymm0
                           mov     r13d, 0
                   .L3:
                           mov     r14, rcx
                           add     r14d, r13d
                           movsxd  r14, r14d
                           vpbroadcastd ymm13, dword ptr [rsi + 4*r14]
                           mov     r15, r13
                           shl     r15d, 5
                           mov     rdx, r12
                           add     edx, r15d
                           vmovups ymm14, ymmword ptr [r8 + 4*rdx]
                           vfmadd231ps ymm1, ymm13, ymm14
                           vmovups ymm15, ymmword ptr [r8 + 4*rdx + 32]
                           vfmadd231ps ymm2, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rsi + 4*r14 + 36]
                           vfmadd231ps ymm3, ymm13, ymm14
                           vfmadd231ps ymm4, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rsi + 4*r14 + 72]
                           vfmadd231ps ymm5, ymm13, ymm14
                           vfmadd231ps ymm6, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rsi + 4*r14 + 108]
                           vfmadd231ps ymm7, ymm13, ymm14
                           vfmadd231ps ymm8, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rsi + 4*r14 + 144]
                           vfmadd231ps ymm9, ymm13, ymm14
                           vfmadd231ps ymm10, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rsi + 4*r14 + 180]
                           vfmadd231ps ymm11, ymm13, ymm14
                           vfmadd231ps ymm12, ymm13, ymm15
                           add     r13d, 1
                           cmp     r13d, 9
                           jl      .L3
                   .L4:
                           mov     r13, rbx
                           add     r13d, r12d
                           movsxd  r12, r13d
                           vmovups ymmword ptr [r9 + 4*r12], ymm1
                           vmovups ymmword ptr [r9 + 4*r12 + 32], ymm2
                           vmovups ymmword ptr [r9 + 4*r12 + 128], ymm3
                           vmovups ymmword ptr [r9 + 4*r12 + 160], ymm4
                           vmovups ymmword ptr [r9 + 4*r12 + 256], ymm5
                           vmovups ymmword ptr [r9 + 4*r12 + 288], ymm6
                           vmovups ymmword ptr [r9 + 4*r12 + 384], ymm7
                           vmovups ymmword ptr [r9 + 4*r12 + 416], ymm8
                           vmovups ymmword ptr [r9 + 4*r12 + 512], ymm9
                           vmovups ymmword ptr [r9 + 4*r12 + 544], ymm10
                           vmovups ymmword ptr [r9 + 4*r12 + 640], ymm11
                           vmovups ymmword ptr [r9 + 4*r12 + 672], ymm12
                           add     ebp, 1
                           cmp     ebp, 2
                           jl      .L2
                   .L5:
                           add     edi, 1
                           cmp     edi, r11d
                           jl      .L1
                   .L0:
                           mov     rbx, qword ptr [rsp]
                           mov     rbp, qword ptr [rsp + 8]
                           mov     r12, qword ptr [rsp + 16]
                           mov     r13, qword ptr [rsp + 24]
                           mov     r14, qword ptr [rsp + 32]
                           mov     r15, qword ptr [rsp + 40]
                           mov     rsp, qword ptr [rsp + 48]
                           vzeroupper
                           ret
                   |});
             test "of scalars" (fun () ->
                 recorded scalars
                 @@ __POS_OF__
                      {|
                           mov     rax, rsp
                           sub     rsp, 32
                           and     rsp, -32
                           mov     qword ptr [rsp + 24], rax
                           mov     qword ptr [rsp], rbx
                           mov     qword ptr [rsp + 8], rbp
                           mov     qword ptr [rsp + 16], r12
                           mov     r8, rdi
                           mov     r9, qword ptr [r8]
                           mov     r10, rsi
                           mov     r11d, dword ptr [r8 + 28]
                           movsxd  r11, r11d
                           mov     rsi, rdx
                           cmp     rsi, r11
                           cmovl   r11, rsi
                           sub     r11d, r10d
                           mov     rsi, qword ptr [r8 + 16]
                           mov     r8, qword ptr [r8 + 8]
                           mov     edi, 3
                           mov     ecx, 0
                           cmp     ecx, r11d
                           jge     .L0
                   .L1:
                           mov     rbx, r10
                           add     ebx, ecx
                           movsxd  rbx, ebx
                           mov     ebp, dword ptr [rsi + 4*rbx]
                           mov     r12d, dword ptr [r8 + 4*rbx]
                           cmp     r12d, ebp
                           cmovl   ebp, r12d
                           mov     rax, rbp
                           mov     rdx, rax
                           sar     edx, 31
                           idiv    eax, edi
                           mov     rbp, rax
                           vmovd   xmm0, ebp
                           vcvtdq2pd xmm0, xmm0
                           vmovsd  qword ptr [r9 + 8*rbx], xmm0
                           add     ecx, 1
                           cmp     ecx, r11d
                           jl      .L1
                   .L0:
                           mov     rbx, qword ptr [rsp]
                           mov     rbp, qword ptr [rsp + 8]
                           mov     r12, qword ptr [rsp + 16]
                           mov     rsp, qword ptr [rsp + 24]
                           vzeroupper
                           ret
                   |});
             test "of a loop and an address past 32 bits" (fun () ->
                 recorded far
                 @@ __POS_OF__
                      {|
                           mov     r8, rdi
                           mov     r8, qword ptr [r8]
                           movabs  r9, 4294967296
                           mov     r10d, 2147483648
                           mov     r11d, 0
                           cmp     r11, r9
                           jge     .L0
                   .L1:
                           mov     rsi, r11
                           add     rsi, r10
                           mov     byte ptr [r8 + rsi], 1
                           add     r11, 1
                           cmp     r11, r9
                           jl      .L1
                   .L0:
                           ret
                   |});
           ];
         test "a value staged in shared memory is read back" sums_staged_rows;
         test "DEBUG=4 prints the listing" prints_its_listing;
         test "domains that compile at once write what one writes"
           compiles_on_domains;
         cases "raises Invalid_argument on a call with" ~id:fst uncallable
           refuses_to_call;
         cases "no kernel is written for" ~id:Fun.id
           [ "x86_64,x86-64-v2"; "x86_64,x86-64-v3,-avx2"; "arm64,apple-m1" ]
           refuses;
       ]
