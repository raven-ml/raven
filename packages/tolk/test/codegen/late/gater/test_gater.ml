open Windtrap
open Tolk

let move u =
  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
    (After_sources Gater.pm_move_gates_from_index)

(* The cases of an input golden are its sink's sources, in order. *)
let case file cell =
  List.nth (Ops.src (Golden.sink file)) (int_of_string (cell "src"))

(* Kernels recorded by gen/codegen/late/gater.py: padding reads through gated
   indices, on the CPU and on CUDA; a convolution with padding; a CUDA sum whose
   partial sums go through workgroup memory under a gated store; a padding of
   emulated longs, whose words' offsets are computed from a gated index. *)
let kernels =
  [ "pad"; "pad_value"; "conv"; "pad_cuda"; "sum_group"; "pad_long_emulated" ]

let kernel name =
  Golden.graph (name ^ "_moved.golden") (fun () ->
      move (Golden.sink (name ^ ".golden")))

(* Under [-u], the whole output of the cases. *)
let recorded_moves =
  if not Golden.updating then []
  else
    [
      Golden.graph "moves_output.golden" (fun () ->
          Ops.sink (List.map move (Ops.src (Golden.sink "moves_input.golden"))));
    ]

(* Generated accesses: a load or a store through an index of one to three
   indices, the load possibly selected under a gate. An index is a variable,
   possibly gated by one of two gates or a negation, and a gated variable is
   possibly gated again, offset as an emulated wide element's word, or ordered
   after a store. An index is also an element read under the gate it has itself,
   as a gather's through a pad. Where one of its gates fails, a gated variable
   is outside every buffer, so that an access that lost a gate raises. *)
type index =
  | Plain of int
  | Gated of int * index
  | Read of int * int
  | Offset of index
  | After of index

type access = { indices : index list; store : bool; select : int option }

let g = Ops.variable ~dtype:Bool "g" (`Bool false) (`Bool true)
let h = Ops.variable ~dtype:Bool "h" (`Bool false) (`Bool true)
let gates = [| g; h; Ops.logical_not g |]

let idx n =
  Ops.variable (Printf.sprintf "i%d" n) (`Int Bigint.zero)
    (`Int (Bigint.of_int 63))

let x = Ops.variable ~dtype:Float32 "x" (`Float (-1.)) (`Float 1.)

(* Twice the indices' range, for the offset words. *)
let buf = Shape.param ~shape:[ Int 128 ] 0 Float32
let places = Shape.param ~shape:[ Int 64 ] 1 Int32
let gated gate i = Ops.where gates.(gate) i Ops.invalid

(* [index_of ~under i] is the index [i] inside the gates [under]. *)
let rec index_of ?(under = []) = function
  | Plain n ->
      let past i gate = Ops.O.(i + Ops.where gates.(gate) (int 0) (int 128)) in
      List.fold_left past (idx n) under
  | Gated (gate, i) -> gated gate (index_of ~under:(gate :: under) i)
  | Read (gate, n) ->
      let place = Ops.index places [ index_of (Gated (gate, Plain n)) ] in
      gated gate (Ops.load place [])
  | Offset i -> Ops.O.((index_of ~under i * int 2) + int 1)
  | After i ->
      Ops.after (index_of ~under i) [ Ops.store (Ops.index buf [ idx 1 ]) x ]

let access { indices; store; select } =
  let at = Ops.index buf (List.map (fun i -> index_of i) indices) in
  if store then Ops.store at x
  else
    let l = Ops.load at [] in
    match select with Some gate -> Ops.where gates.(gate) l x | None -> l

let index =
  let open Gen in
  let gate = int_range 0 2 in
  let plain = map (fun n -> Plain n) (int_range 0 1) in
  let gated =
    let+ gate = gate and+ i = plain in
    Gated (gate, i)
  in
  frequency
    [
      (1, plain);
      (3, gated);
      ( 1,
        let+ outer = gate and+ i = gated in
        Gated (outer, i) );
      (1, map (fun i -> Offset i) gated);
      (1, map (fun i -> After i) gated);
      ( 1,
        let+ gate = gate and+ n = int_range 0 1 in
        Read (gate, n) );
    ]

let sink_of ~indices =
  let open Gen in
  let access =
    let+ indices = list ~size:indices index
    and+ store = bool
    and+ select = option (int_range 0 2) in
    access { indices; store; select }
  in
  map Ops.sink (list ~size:(int_range 1 3) access)

let graph_pp ppf u = Format.pp_print_string ppf (Graph.to_string u)
let accesses = Gen.with_pp graph_pp (sink_of ~indices:(Gen.int_range 1 3))
let one_index = Gen.with_pp graph_pp (sink_of ~indices:(Gen.constant 1))

(* Accesses of one index, which the interpreter evaluates, with values of the
   gates, the indices and the stored value. *)
type binding = { g : bool; h : bool; i0 : int; i1 : int }

let evaluated =
  let open Gen in
  let binding =
    let+ g = bool
    and+ h = bool
    and+ i0 = int_range 0 63
    and+ i1 = int_range 0 63 in
    { g; h; i0; i1 }
  in
  with_pp
    (fun ppf (u, b) ->
      Format.fprintf ppf "%a@.at g=%b h=%b i0=%d i1=%d" graph_pp u b.g b.h b.i0
        b.i1)
    (pair (sink_of ~indices:(constant 1)) binding)

let write = triple int int Dtypes.value
let elements = Array.init 128 (fun i -> `Float (Float.of_int i +. 0.5))
let held_places = Array.init 64 (fun i -> `Int (Bigint.of_int (127 - i)))

let vars b =
  [
    ("g", `Bool b.g);
    ("h", `Bool b.h);
    ("i0", `Int (Bigint.of_int b.i0));
    ("i1", `Int (Bigint.of_int b.i1));
    ("x", `Float 0.25);
  ]

(* What the accesses under [u] compute: the value of each load, and the writes
   of the stores. *)
let computed b u =
  let vars = vars b and buffers = [ (0, elements); (1, held_places) ] in
  let loads = List.filter (fun a -> Ops.op a <> Op.Store) (Ops.src u) in
  ( List.map (Interpreter.eval ~vars ~buffers) loads,
    Interpreter.writes ~vars ~buffers u )

(* Whether [a] is a gated value, [where g i invalid]. *)
let gated_value a = Ops.op a = Op.Where && Ops.is_invalid (Ops.nth a 2)

(* Whether a node under [u] satisfies [f]. *)
let reaches f u = List.exists f (Ops.toposort ~calls:Enter u)

(* Whether an access of [u] reads through an index whose gate fails at [b]. *)
let gate_fails b u =
  reaches
    (fun a ->
      gated_value a
      && Interpreter.eval ~vars:(vars b) (Ops.nth a 0) = `Bool false)
    u

(* A load or a store through an index whose first index is gated by an invalid
   alternative, which no target renders. *)
let gated_first_index u =
  let first_gated p =
    match Ops.src p with _ :: i :: _ -> gated_value i | _ -> false
  in
  match (Ops.op u, Ops.src u) with
  | Op.Load, [ p ] | Op.Store, [ p; _ ] ->
      (Ops.op p = Op.Index || Ops.op p = Op.Shrink) && first_gated p
  | _ -> false

(* The value of [u] where the gate [g] is [gate], the gated index [i0] reading
   [buffers]. *)
let eval ~buffers gate u =
  Interpreter.eval
    ~vars:[ ("g", `Bool gate); ("i0", `Int Bigint.zero) ]
    ~buffers u

(* [where g (cast l w) a] of a gated load [l] of [buf], converted to [w]. *)
let selection buf w a =
  let l = Ops.load (Ops.index buf [ Ops.where g (idx 0) Ops.invalid ]) [] in
  Ops.where g (Ops.cast l w) a

(* Moving the gates computes [u]'s value where the gate fails and holds. *)
let keeps_value ~buffers u =
  List.iter
    (fun gate ->
      equal ~msg:(string_of_bool gate) Dtypes.const (eval ~buffers gate u)
        (eval ~buffers gate (move u)))
    [ false; true ]

(* Selections of a gated load of any stored type converted to any other, whose
   alternative is a constant of the conversion's type, a NaN and the infinities
   drawn often, or a float conversion of a constant of any type. A NaN or an
   infinity has no integer value, and an integer of a wide type may round to an
   infinity in a narrow float. *)
let is_non_finite = function `Float f -> not (Float.is_finite f) | _ -> false

let converted_selections =
  let open Gen in
  let non_finite =
    of_list
      [ `Float Float.nan; `Float Float.infinity; `Float Float.neg_infinity ]
  in
  let const_of dt =
    let+ v =
      if Dtype.is_int dt then Dtypes.value_of dt
      else frequency [ (1, non_finite); (3, Dtypes.value_of dt) ]
    in
    Ops.const ~dtype:dt (v :> Dtype.const)
  in
  let alternative w =
    if not (Dtype.is_float w) then const_of w
    else
      frequency
        [
          (1, const_of w);
          ( 1,
            let* s = Dtypes.stored in
            let+ c = const_of s in
            Ops.cast c w );
        ]
  in
  let selected =
    let* d = Dtypes.stored in
    let* w = Dtypes.stored in
    let+ a = alternative w in
    (d, selection (Shape.param ~shape:[ Int 64 ] 0 d) w a)
  in
  with_pp
    (fun ppf (_, u) -> Format.pp_print_string ppf (Graph.to_string u))
    selected

let gated_accesses u =
  List.filter gated_first_index (Ops.toposort ~calls:Enter u)

(* Whether [u] gates a gated value again, computes an offset from one, or orders
   one after a store. *)
let gated_twice = reaches (fun a -> gated_value a && gated_value (Ops.nth a 1))

let offset_gated =
  reaches (fun a -> Ops.op a = Op.Mul && List.exists gated_value (Ops.src a))

let after_gated =
  reaches (fun a -> Ops.op a = Op.After && gated_value (Ops.nth a 0))

(* Whether [u] gates an element read under the same gate. *)
let read_gated =
  reaches (fun a ->
      gated_value a
      &&
      match (Ops.op (Ops.nth a 1), Ops.src (Ops.nth a 1)) with
      | Op.Load, [ p ] ->
          let i = Ops.nth p 1 in
          gated_value i && Ops.nth i 0 == Ops.nth a 0
      | _ -> false)

(* The loads and stores of [u] whose address holds {!Ops.invalid}, which no
   target renders. *)
let invalid_addresses u =
  let invalid_address a =
    match (Ops.op a, Ops.src a) with
    | (Op.Load | Op.Store), p :: _ -> reaches Ops.is_invalid p
    | _ -> false
  in
  List.filter invalid_address (Ops.toposort ~calls:Enter u)

(* A selection of a gated load converted to another type, [where g (cast l) a],
   read where the gate fails and holds: the moved load computes the selection,
   for an alternative [a] that the load's own type holds and for one it does
   not, a subnormal, a fraction, a zero's sign, a magnitude it rounds, and a NaN
   or an infinity, which no integer holds. *)
let converted =
  let narrow = Shape.param ~shape:[ Int 64 ] 1 Float16 in
  let bytes = Shape.param ~shape:[ Int 64 ] 2 Int8 in
  let buffers =
    [
      (1, Array.make 64 (`Float 3.)); (2, Array.make 64 (`Int (Bigint.of_int 3)));
    ]
  in
  cases "keeps the value of a selection of a converted gated load of"
    ~id:(fun (buf, a) ->
      Format.asprintf "%a with %h" Dtype.pp (Ops.dtype buf) a)
    [
      (narrow, 2.);
      (narrow, 0x1p-149);
      (narrow, 0x1.0001p0);
      (narrow, -0.);
      (narrow, 1e10);
      (bytes, 2.);
      (bytes, 0.5);
      (bytes, -0.);
      (bytes, Float.infinity);
      (bytes, Float.neg_infinity);
      (bytes, Float.nan);
    ]
    (fun (buf, a) ->
      keeps_value ~buffers
        (selection buf Float32 (Ops.const ~dtype:Float32 (`Float a))))

(* A selection of a gated load of [n] elements whose alternative has [m] lanes,
   as a row's element is against a column's unrolled ones: a side of one lane is
   every lane's. *)
let of_lanes =
  let buffers = [ (0, elements) ] in
  let lane k v = if Shape.shape v = [] then v else Ops.index v [ Ops.int k ] in
  cases "keeps each lane of a selection between a gated load and another value"
    ~id:(fun (n, m) -> Printf.sprintf "%d lanes and %d" n m)
    [ (1, 4); (4, 1); (4, 4) ]
    (fun (n, m) ->
      let at = Ops.where g (idx 0) Ops.invalid in
      let place =
        if n = 1 then Ops.index buf [ at ]
        else Ops.v Op.Shrink ~src:[ buf; at; Ops.int n ]
      in
      let other k = Ops.float ~dtype:Float32 (Float.of_int (-k)) in
      let a =
        if m = 1 then other 1 else Ops.v Op.Stack ~src:(List.init m other)
      in
      let u = Ops.where g (Ops.load place []) a in
      let moved = move u in
      List.iter
        (fun gate ->
          let lanes u =
            List.init (max n m) (fun k -> eval ~buffers gate (lane k u))
          in
          equal ~msg:(string_of_bool gate) (list Dtypes.const) (lanes u)
            (lanes moved))
        [ false; true ])

(* The constant a selection's alternative holds, through a cast or not. *)
let rec alternative_value u =
  match Ops.op u with
  | Op.Cast -> alternative_value (Ops.nth u 0)
  | _ -> Interpreter.eval u

let pm_move_gates_from_index =
  group "pm_move_gates_from_index"
    [
      group "moves each access's gate as its golden states"
        (Golden.cases "moves.golden" (fun cell ->
             equal Uops.uop
               (case "moves_output.golden" cell)
               (move (case "moves_input.golden" cell)))
         :: List.map kernel kernels
        @ recorded_moves);
      prop "leaves no access through a first index gated by invalid" accesses
        (fun u ->
          cover "an access reads through a gated first index"
            (gated_accesses u <> []);
          cover "an access reads through a gate gated again" (gated_twice u);
          equal (list Uops.uop) [] (gated_accesses (move u)));
      prop "leaves no invalid value in the address of an access of one index"
        one_index (fun u ->
          cover "an address gates a gated index again" (gated_twice u);
          cover "an address offsets a gated index" (offset_gated u);
          cover "an address orders a gated index after a store" (after_gated u);
          cover "an address is read under its own gate" (read_gated u);
          equal (list Uops.uop) [] (invalid_addresses (move u)));
      cases "leaves no invalid value in an address of each kernel" ~id:Fun.id
        kernels (fun name ->
          equal (list Uops.uop) []
            (invalid_addresses (move (Golden.sink (name ^ ".golden")))));
      prop "keeps each load's value and each store's writes" evaluated
        (fun (u, b) ->
          cover "an access reads where its gate fails" (gate_fails b u);
          cover "an address offsets a gated index" (offset_gated u);
          cover "an address orders a gated index after a store" (after_gated u);
          cover "an address is read under its own gate" (read_gated u);
          equal
            (pair (list Dtypes.const) (list write))
            (computed b u)
            (computed b (move u)));
      prop "is idempotent" accesses (Law.idempotent Uops.uop move);
      converted;
      of_lanes;
      prop
        "keeps the value of a selection of a gated load of any type converted \
         to any other"
        ~count:500 converted_selections (fun (d, u) ->
          let w = Ops.dtype u and a = Ops.nth u 2 in
          cover "the alternative is not finite"
            (is_non_finite (alternative_value a));
          cover "the load's type is narrower than the selection's"
            (Dtype.itemsize d < Dtype.itemsize w);
          let one = Dtype.truncate d (`Int Bigint.one) in
          keeps_value ~buffers:[ (0, Array.make 64 one) ] u);
    ]

let () = exit (run "Tolk.Gater" [ pm_move_gates_from_index ])
