(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Tolk.Regalloc, on lists of a toy instruction set (Toy). Each list
   allocated here is checked (Allocation), and run before and after. *)

open Windtrap
open Tolk

(* Nests of loops

   An instruction names the values it reads by how long ago they were made, and
   an accumulator by how long ago it was set first, modulo their number. What is
   made in a loop is named in it alone, but for a new accumulator that each
   [Repeat] sets last, to what it made last. *)

type instr =
  | Imm of int
  | Alu of Op.t * int * int
  | Shift of Op.t * int * int
  | Divide of int * int
  | Divide_free of int * int (* its two results in any registers *)
  | Away of int * int (* its result in no operand's register *)
  | Onto of int * int (* over its first operand, which is no other *)
  | Select of int * int * int * int
  | Lanes of int * int
  | Lanes_alu of Op.t * int * int
  | Fma of int * int * int
  | Start of int (* a new accumulator *)
  | Step of Op.t * int * int
  | Set of int * int
  | Get of int
  | Start_lanes of int
  | Step_lanes of int * int * int
  | Get_lanes of int
  | Write of int
  | Write_lanes of int
  | Loop of trips * instr list
  | Repeat of int * instr list (* tested at its end: so many trips, or one *)

and trips = Constant of int | Value of int (* a value, modulo 4 *)

let rec pp ppf = function
  | Imm n -> Format.fprintf ppf "Imm %d" n
  | Alu (o, a, b) -> Format.fprintf ppf "Alu (%s, %d, %d)" (Op.name o) a b
  | Shift (o, a, b) -> Format.fprintf ppf "Shift (%s, %d, %d)" (Op.name o) a b
  | Divide (a, b) -> Format.fprintf ppf "Divide (%d, %d)" a b
  | Divide_free (a, b) -> Format.fprintf ppf "Divide_free (%d, %d)" a b
  | Away (a, b) -> Format.fprintf ppf "Away (%d, %d)" a b
  | Onto (a, b) -> Format.fprintf ppf "Onto (%d, %d)" a b
  | Select (a, b, c, d) -> Format.fprintf ppf "Select (%d, %d, %d, %d)" a b c d
  | Lanes (a, b) -> Format.fprintf ppf "Lanes (%d, %d)" a b
  | Lanes_alu (o, a, b) ->
      Format.fprintf ppf "Lanes_alu (%s, %d, %d)" (Op.name o) a b
  | Fma (a, b, c) -> Format.fprintf ppf "Fma (%d, %d, %d)" a b c
  | Start a -> Format.fprintf ppf "Start %d" a
  | Step (o, k, a) -> Format.fprintf ppf "Step (%s, %d, %d)" (Op.name o) k a
  | Set (k, a) -> Format.fprintf ppf "Set (%d, %d)" k a
  | Get k -> Format.fprintf ppf "Get %d" k
  | Start_lanes a -> Format.fprintf ppf "Start_lanes %d" a
  | Step_lanes (k, a, b) -> Format.fprintf ppf "Step_lanes (%d, %d, %d)" k a b
  | Get_lanes k -> Format.fprintf ppf "Get_lanes %d" k
  | Write a -> Format.fprintf ppf "Write %d" a
  | Write_lanes a -> Format.fprintf ppf "Write_lanes %d" a
  | Loop (trips, body) ->
      let pp_trips ppf = function
        | Constant n -> Format.fprintf ppf "Constant %d" n
        | Value a -> Format.fprintf ppf "Value %d" a
      in
      Format.fprintf ppf "@[<hv 2>Loop (%a, %a)@]" pp_trips trips pp_nest body
  | Repeat (n, body) ->
      Format.fprintf ppf "@[<hv 2>Repeat (%d, %a)@]" n pp_nest body

and pp_nest ppf nest =
  Format.fprintf ppf "@[<hv>[%a]@]"
    (Format.pp_print_list ~pp_sep:(fun ppf () -> Format.fprintf ppf ";@ ") pp)
    nest

(* What an instruction may name. *)
type scope = {
  ints : Ops.t list;
  vectors : Ops.t list;
  sums : Ops.t list;
  vector_sums : Ops.t list;
}

type builder = {
  machine : Toy.machine;
  output : Ops.t; (* the address every write stores at *)
  mutable lines : Ops.t list; (* reversed *)
  mutable made : int;
  mutable buffers : Ops.t list;
}

let lanes = 4
let i32 n = Ops.int ~dtype:Int32 n

let next b =
  b.made <- b.made + 1;
  b.made

let line b u =
  b.lines <- u :: b.lines;
  u

(* [u] as no line before read it, so that a line that reads it is its own. *)
let anew b u = line b (Ops.after u [ Ops.int (next b) ])
let nth us k = List.nth us (k mod List.length us)

let ins b ?regs ?(lanes = 1) u name srcs =
  line b (Toy.ins ?regs ~lanes (anew b u) name srcs)

let imm b n = line b (Toy.imm (anew b (i32 n)))

(* The operands an instruction copies first are lines before it. *)
let after_copies b u =
  List.iter
    (fun s -> if Isa.is_copy s then ignore (line b s))
    (Ops.src_without_body u);
  line b u

let start b n x =
  let buf =
    Shape.placeholder ~slot:(-next b) ~addrspace:Reg [ n ] Dtype.Int32
  in
  b.buffers <- buf :: b.buffers;
  ignore (line b (Toy.set b.machine buf (anew b x)));
  buf

let get b buf = line b (Isa.copy (anew b buf))
let set b buf x = ignore (line b (Toy.set b.machine buf (anew b x)))

(* [x], made a divisor. *)
let divisor b x = ins b (ins b x "AND" [ imm b 7 ]) "ADD" [ imm b 1 ]

(* Where [list_of] writes: the first argument. *)
let output = Ops.ins ~dtype:Uint64 (i32 0) "arg" []

(* Branches

   [branch jump body] is the lines of a branch that [jump place] skips. *)
let branch ~id jump body =
  let r = Ops.range ~dtype:Int32 (Int 1) [ id ] in
  let r = Ops.replace r ~src:[ jump (Ops.v Op.Noop ~arg:(Ops.arg r)) ] in
  (r :: body) @ [ Ops.end_ (Ops.v Op.Noop) [ r ] ]

let unless_zero x place = Ops.ins ~dtype:Void place "jz" [ x ]
let below a b place = Ops.ins ~dtype:Void place "jge" [ Toy.cmp a (i32 b) ]

(* The lines that [body] adds, in a branch that [jump place] skips. *)
let in_branch b jump body =
  match branch ~id:(next b) jump [] with
  | [ start; stop ] ->
      ignore (line b start);
      let made = body () in
      ignore (line b stop);
      made
  | _ -> assert false

(* A loop of [bound] trips, or one, as selection makes it
   ({!Isa.counted_loops}): each runs the lines that [trip loop count] adds, with
   [count] the register buffer of the trips before it. *)
let repeated b bound trip =
  let count = start b 1 (imm b 0) in
  let loop = line b (Ops.loop (next b)) in
  let made = trip loop count in
  let counted = ins b (get b count) "ADD" [ imm b 1 ] in
  set b count counted;
  let again = line b (Toy.cmp (anew b counted) bound) in
  ignore (line b (Ops.ins ~dtype:Void loop "jne" [ again ]));
  ignore (line b (Isa.label (Toy.exit_of loop)));
  made

(* The same, of no trip where [bound] is zero. *)
let counted b bound trip =
  match Selection.literal bound with
  | Some n when Int64.compare n 0L > 0 -> repeated b bound trip
  | _ ->
      let none place =
        let some = line b (Toy.cmp (imm b 0) bound) in
        line b (Ops.ins ~dtype:Void place "jge" [ some ])
      in
      in_branch b none (fun () -> repeated b bound trip)

let rec instr b s = function
  | Imm n -> { s with ints = imm b n :: s.ints }
  | Alu (o, i, j) ->
      let x = ins b (nth s.ints i) (Op.name o) [ nth s.ints j ] in
      { s with ints = x :: s.ints }
  | Shift (o, i, j) ->
      let by = ins b (nth s.ints j) "AND" [ imm b 7 ] in
      let x = Toy.shift b.machine o (anew b (nth s.ints i)) (anew b by) in
      { s with ints = after_copies b x :: s.ints }
  | Divide (i, j) ->
      let by = divisor b (nth s.ints j) in
      let x = Toy.div b.machine (anew b (nth s.ints i)) (anew b by) in
      let x = after_copies b x in
      { s with ints = line b (Isa.copy (anew b x)) :: s.ints }
  | Divide_free (i, j) ->
      let by = divisor b (nth s.ints j) in
      let any = Isa.one_of (Toy.general b.machine) in
      let x = ins b ~regs:[ any; any ] (nth s.ints i) "div" [ by ] in
      { s with ints = x :: s.ints }
  | Away (i, j) ->
      { s with ints = ins b (nth s.ints i) "away" [ nth s.ints j ] :: s.ints }
  | Onto (i, j) ->
      { s with ints = ins b (nth s.ints i) "onto" [ nth s.ints j ] :: s.ints }
  | Select (i, j, k, l) ->
      let flags = line b (Toy.cmp (anew b (nth s.ints k)) (nth s.ints l)) in
      let x = Toy.select (nth s.ints i) (anew b (nth s.ints j)) flags in
      { s with ints = line b x :: s.ints }
  | Lanes (i, j) ->
      let x = nth s.ints i and y = nth s.ints j in
      { s with vectors = ins b ~lanes x "STACK" [ y; y; x ] :: s.vectors }
  | Lanes_alu (o, i, j) ->
      let x = ins b ~lanes (nth s.vectors i) (Op.name o) [ nth s.vectors j ] in
      { s with vectors = x :: s.vectors }
  | Fma (i, j, k) ->
      let v = nth s.vectors in
      { s with vectors = ins b ~lanes (v k) "fma" [ v i; v j ] :: s.vectors }
  | Start i -> { s with sums = start b 1 (nth s.ints i) :: s.sums }
  | Step (o, k, i) ->
      let sum = nth s.sums k in
      set b sum (ins b (get b sum) (Op.name o) [ nth s.ints i ]);
      s
  | Set (k, i) ->
      set b (nth s.sums k) (nth s.ints i);
      s
  | Get k -> { s with ints = get b (nth s.sums k) :: s.ints }
  | Start_lanes i ->
      let x = start b lanes (nth s.vectors i) in
      { s with vector_sums = x :: s.vector_sums }
  | Step_lanes (k, i, j) ->
      let sum = nth s.vector_sums k and v = nth s.vectors in
      set b sum (ins b ~lanes (get b sum) "fma" [ v i; v j ]);
      s
  | Get_lanes k -> { s with vectors = get b (nth s.vector_sums k) :: s.vectors }
  | Write i ->
      write b "st" (nth s.ints i);
      s
  | Write_lanes i ->
      write b "st.4" (nth s.vectors i);
      s
  | Loop (trips, body) ->
      let bound =
        match trips with
        | Constant n -> i32 n
        | Value i -> ins b (nth s.ints i) "AND" [ imm b 3 ]
      in
      let trip _ count = nest b { s with ints = get b count :: s.ints } body in
      ignore (counted b bound trip);
      s
  | Repeat (trips, body) ->
      let trip _ _ = start b 1 (List.hd (nest b s body).ints) in
      { s with sums = repeated b (i32 trips) trip :: s.sums }

and write b name x =
  ignore (line b (Ops.ins ~dtype:Void (anew b b.output) name [ x ]))

and nest b s = List.fold_left (instr b) s

(* The list of [instrs], which may name a value 1, one of 1 in every lane, and
   an accumulator that starts from each. *)
let list_of machine instrs =
  let b = { machine; output; lines = []; made = 0; buffers = [] } in
  ignore (line b output);
  let one = imm b 1 in
  let ones = ins b ~lanes one "STACK" [ one; one; one ] in
  let s = { ints = [ one ]; vectors = [ ones ]; sums = []; vector_sums = [] } in
  let s = instr b s (Start 0) in
  let s = instr b s (Start_lanes 0) in
  ignore (nest b s instrs);
  b.buffers @ List.rev b.lines

let index = Gen.int_range 0 11
let op_of ops = Gen.of_list ~pp:Op.pp ops

let copies_first =
  let open Gen in
  [
    ( 2,
      map
        (fun (o, a, b) -> Shift (o, a, b))
        (triple (op_of Op.[ Shl; Shr ]) index index) );
    (2, map (fun (a, b) -> Divide (a, b)) (pair index index));
  ]

let straight =
  let open Gen in
  let two make = map (fun (a, b) -> make a b) (pair index index) in
  let three make =
    map (fun (a, b, c) -> make a b c) (triple index index index)
  in
  [
    (3, map (fun a -> Write a) index);
    (2, map (fun a -> Write_lanes a) index);
    (4, map (fun n -> Imm n) (int_range (-9) 9));
    ( 6,
      map
        (fun (o, a, b) -> Alu (o, a, b))
        (triple (op_of Op.[ Add; Mul; Sub; Xor ]) index index) );
    ( 3,
      map
        (fun (a, b, c, d) -> Select (a, b, c, d))
        (quad index index index index) );
    (2, two (fun a b -> Divide_free (a, b)));
    (3, two (fun a b -> Away (a, b)));
    (3, two (fun a b -> Onto (a, b)));
    (3, two (fun a b -> Lanes (a, b)));
    ( 3,
      map
        (fun (o, a, b) -> Lanes_alu (o, a, b))
        (triple (op_of Op.[ Add; Sub ]) index index) );
    (3, three (fun a b c -> Fma (a, b, c)));
    (2, map (fun a -> Start a) index);
    ( 4,
      map
        (fun (o, k, a) -> Step (o, k, a))
        (triple (op_of Op.[ Add; Sub ]) index index) );
    (2, two (fun k a -> Set (k, a)));
    (3, map (fun k -> Get k) index);
    (1, map (fun a -> Start_lanes a) index);
    (3, three (fun k a b -> Step_lanes (k, a, b)));
    (2, map (fun k -> Get_lanes k) index);
  ]

let trips =
  Gen.(
    one_of
      [
        map (fun n -> Constant n) (int_range 0 3); map (fun a -> Value a) index;
      ])

let rec body instrs depth =
  let within gen loop =
    Gen.map (fun (t, b) -> loop t b) (Gen.pair gen (body instrs (depth - 1)))
  in
  let loops () =
    [
      (8, within trips (fun t b -> Loop (t, b)));
      (2, within (Gen.int_range 0 2) (fun n b -> Repeat (n, b)));
    ]
  in
  let instrs = if depth = 0 then instrs else loops () @ instrs in
  Gen.list ~size:(Gen.int_range 0 12) (Gen.frequency instrs)

(* Nests whose instructions take any register, and nests some of whose take one
   alone. *)
let free_nests = Gen.with_pp pp_nest (body straight 3)
let nests = Gen.with_pp pp_nest (body (copies_first @ straight) 3)

(* Running *)

let store =
  let pp ppf (s : Toy.store) =
    Format.fprintf ppf "%d[%d] = %a" s.slot s.element (Testable.pp Dtypes.value)
      s.value
  in
  let equal (a : Toy.store) (b : Toy.store) =
    a.slot = b.slot && a.element = b.element
    && Testable.equal Dtypes.value a.value b.value
  in
  Testable.make ~pp ~equal

let count name lines =
  List.length (List.filter (fun u -> Isa.code u = Some name) lines)

(* Whether an instruction reads an operand from a slot (Toy). *)
let reads_slot u =
  Option.fold (Isa.code u) ~none:false ~some:(Fun.flip String.contains '@')

(* Allocates the list, checked, and runs it before and after. *)
let allocated machine lines =
  let before, after =
    Allocation.allocate ~sets_flags:Toy.sets_flags (Toy.isa machine) lines
  in
  equal (list store) (Toy.run before) (Toy.run after);
  after

(* The last [n] values [lines] stores, in order. *)
let last_stored n lines =
  let value (s : Toy.store) =
    match s.value with
    | `Int z -> Bigint.to_int z
    | _ -> failf "a list stored no integer"
  in
  let stored = List.map value (Toy.run lines) in
  List.drop (List.length stored - n) stored

let rec exists p = function
  | (Loop (_, body) | Repeat (_, body)) as i ->
      p i || List.exists (exists p) body
  | i -> p i

let few = { Toy.general = 4; vector = 3 }
let many = { Toy.general = 16; vector = 16 }

(* Each trip sets an accumulator to its count less the accumulator, which the
   instruction reads after its first operand. *)
let subtracted_from =
  [ Loop (Constant 3, [ Get 0; Alu (Sub, 1, 0); Set (0, 0) ]); Get 0; Write 0 ]

let runs_the_same name machine =
  prop name ~count:400 ~examples:[ subtracted_from ] nests (fun nest ->
      let after = allocated machine (list_of machine nest) in
      let has p = List.exists (exists p) nest in
      let is_filled = count "fill" after > 0 in
      cover ~share:0.1 "fills" (is_filled || machine == many);
      cover "an operand in a slot"
        (List.exists reads_slot after || machine == many);
      cover "a loop of no trip"
        (has (function Loop (Constant 0, _ :: _) -> true | _ -> false));
      cover "a loop in a loop"
        (has (function
          | Loop (_, b) ->
              List.exists (function Loop _ -> true | _ -> false) b
          | _ -> false));
      cover "a loop tested at its end"
        (has (function Repeat _ -> true | _ -> false));
      cover "a fixed register" (has (function Divide _ -> true | _ -> false));
      cover "flags" (has (function Select _ -> true | _ -> false)))

(* Where every register fits *)

(* The most registers in use at a line, of each file. One is in use from the
   first line that writes it to the last that reads or writes it, and to the end
   of each loop that does and starts after the first. *)
let pressure isa lines =
  let registers u = Isa.defined isa u in
  let name (d : Isa.defined) = d.name in
  let lines = Array.of_list lines in
  let n = Array.length lines in
  let opens = Ops.Tbl.create 8 and loops = ref [] in
  let spans = Ops.Tbl.create 64 in
  let mention i r =
    let first, _ = Option.value (Ops.Tbl.find_opt spans r) ~default:(i, i) in
    Ops.Tbl.replace spans r (first, i)
  in
  let close i s =
    Option.iter
      (fun first -> loops := (first, i) :: !loops)
      (Ops.Tbl.find_opt opens s)
  in
  Array.iteri
    (fun i u ->
      match Ops.op u with
      | Op.Range -> Ops.Tbl.replace opens u i
      | Op.Call ->
          if not (Isa.is_label u) then List.iter (close i) (Ops.src u);
          List.iter (mention i)
            (List.filter_map Isa.vdef (Ops.src_without_body u));
          List.iter (mention i) (List.map name (registers u))
      | _ -> ())
    lines;
  let is_vector r =
    let is_r d = name d == r in
    let of_ u = List.find_opt is_r (registers u) in
    let { Isa.choices; _ } = Option.get (Array.find_map of_ lines) in
    (Ops.param_arg_of (List.hd choices)).slot >= Toy.first_vector
  in
  let used = Array.make n 0 and used_vectors = Array.make n 0 in
  Ops.Tbl.iter
    (fun r (first, last) ->
      let extend last (opens, closes) =
        if first < opens && opens < last then Int.max last closes else last
      in
      (* the loops by their ends, the outermost last *)
      let last = List.fold_left extend last (List.rev !loops) in
      let used = if is_vector r then used_vectors else used in
      for i = first to last do
        used.(i) <- used.(i) + 1
      done)
    spans;
  let most = Array.fold_left Int.max 1 in
  { Toy.general = most used; vector = most used_vectors }

let fits =
  prop "a list whose registers fit the files spills none" ~count:400 free_nests
    (fun nest ->
      let before, _ =
        Allocation.allocate ~sets_flags:Toy.sets_flags (Toy.isa many)
          (list_of many nest)
      in
      let machine = pressure (Toy.isa many) before in
      assume (machine.general <= 30 && machine.vector <= 32);
      cover ~share:0.1 "more values than a file of 4" (machine.general > 4);
      let after = allocated machine (list_of machine nest) in
      equal int ~msg:"spills" 0 (count "spill" after);
      equal int ~msg:"fills" 0 (count "fill" after))

(* Accumulators

   A tile: each trip adds to each of [sums] accumulators a product of one of two
   vectors and one broadcast value. *)
let tile machine ~step sums =
  let b = { machine; output; lines = []; made = 0; buffers = [] } in
  ignore (line b output);
  let zero = ins b ~lanes (imm b 0) "STACK" (List.init 3 (fun _ -> imm b 0)) in
  let bufs = List.init sums (fun _ -> start b lanes zero) in
  counted b (i32 3) (fun _ count ->
      let i = get b count in
      let broadcast () = ins b ~lanes i "STACK" (List.init 3 (fun _ -> i)) in
      let vectors = List.init 2 (fun _ -> broadcast ()) in
      let row k =
        let x = broadcast () in
        List.iteri
          (fun i v ->
            let buf = List.nth bufs ((2 * k) + i) in
            set b buf (step b (get b buf) v x))
          vectors
      in
      List.iter row (List.init (sums / 2) Fun.id));
  List.iter (fun buf -> write b "st.4" (get b buf)) bufs;
  b.buffers @ List.rev b.lines

let fmas b sum v x =
  ins b ~lanes (ins b ~lanes sum "fma" [ v; x ]) "fma" [ x; v ]

let fma b sum v x = ins b ~lanes sum "fma" [ v; x ]
let add b sum v x = ins b ~lanes (ins b ~lanes v "MUL" [ x ]) "ADD" [ sum ]
let add_fma b sum v x = fma b (ins b ~lanes v "ADD" [ sum ]) x v
let fma_add_fma b sum v x = add_fma b (fma b sum v x) v x

(* The lines of the last loop. *)
let in_loop lines =
  let rec go found within = function
    | [] -> List.rev found
    | u :: rest when Ops.is Op.Range u -> go [] true rest
    | u :: rest when Isa.code u = Some "jne" -> go found false rest
    | u :: rest -> go (if within then u :: found else found) within rest
  in
  go [] false lines

let stays_in_place ?(steps = 12) step vector =
  let machine = { Toy.general = 8; vector } in
  let after = allocated machine (tile machine ~step 12) in
  let loop = in_loop after in
  equal int ~msg:"vector instructions in the loop" steps
    (count "ADD.4" loop + count "fma.4" loop);
  equal int ~msg:"moves in the loop" 0 (count "mov" loop);
  equal int ~msg:"spills" 0 (count "spill" after);
  equal int ~msg:"fills" 0 (count "fill" after)

let in_place name ?steps step vector =
  test name (fun () -> stays_in_place ?steps step vector)

(* A trip that makes as many vectors as there are registers before it adds to
   either of two sums, which leave their registers and are each read from their
   slot once. *)
let filled_once () =
  let vectors = List.init few.vector (fun k -> Lanes (0, k)) in
  let trip =
    vectors
    @ [ Lanes_alu (Add, 0, 1); Lanes_alu (Add, 0, 3) ]
    @ [ Step_lanes (0, 0, 0); Step_lanes (1, 0, 0) ]
  in
  let sums = [ Imm 1; Start_lanes 0; Start_lanes 0 ] in
  let read = [ Get_lanes 0; Write_lanes 0; Get_lanes 1; Write_lanes 0 ] in
  let nest = sums @ [ Loop (Constant 3, trip) ] @ read in
  let loop = in_loop (allocated few (list_of few nest)) in
  let from_slot = List.length (List.filter reads_slot loop) in
  equal int ~msg:"reads of a slot in the loop" 2 (count "fill" loop + from_slot)

(* A register stored before a loop, evicted before it, stored again in the loop
   and read after it. *)
let read_after_loop trips expected =
  let nest =
    [ Imm 5; Start 0 ]
    @ List.init 4 (fun k -> Alu (Add, 0, k))
    @ [ Write 0; Write 1; Write 2; Write 3 ]
    @ [ Loop (Constant trips, [ Imm 7; Set (0, 0) ]); Get 0; Write 0 ]
  in
  let after = allocated few (list_of few nest) in
  greater int ~msg:"spills" ~than:0 (count "spill" after);
  equal (list int) ~msg:"read after the loop" [ expected ] (last_stored 1 after)

(* More constants than registers, each read twice. *)
let remade () =
  let write = List.init 6 (fun k -> Write k) in
  let nest = List.init 6 (fun n -> Imm n) @ write @ write in
  let after = allocated few (list_of few nest) in
  equal int ~msg:"spills" 0 (count "spill" after);
  equal (list int) [ 5; 4; 3; 2; 1; 0 ] (last_stored 6 after)

(* Registers of few choices *)

let vreg ?(choices = Toy.general few) slot = Isa.vreg slot Int32 choices
let made ?choices slot n = Ops.ins ~regs:[ vreg ?choices slot ] (i32 n) "imm" []

(* [lines], then each of [xs] stored, and what that stores. *)
let stored lines xs =
  let write x = Ops.ins ~dtype:Void output "st" [ x ] in
  let after = allocated few (output :: (lines @ List.map write xs)) in
  last_stored (List.length xs) after

(* A quotient that may take any register, and a remainder that must take the
   first, where the dividend is. *)
let one_result_fixed () =
  let rest = vreg ~choices:[ Isa.reg 0 ] (-4) in
  let a = made (-1) 17 and b = made (-2) 5 in
  let q = Ops.ins ~regs:[ vreg (-3); rest ] a "div" [ b ] in
  equal (list int) [ 3; 5 ] (stored [ a; b; q ] [ q; b ])

(* The same, where the register of the quotient is the dividend's own. *)
let fixed_result_moves_one () =
  let rest = vreg ~choices:[ Isa.reg 0 ] (-4) in
  let a = made (-1) 17 and b = made (-2) 5 in
  let q = Ops.ins ~regs:[ vreg (-1); rest ] a "div" [ b ] in
  equal (list int) [ 3; 5 ] (stored [ a; b; q ] [ q; b ])

(* An instruction that writes over its first operand, into the register it reads
   its second from. *)
let over_its_second () =
  let a = made (-1) 17 and b = made (-2) 5 in
  let d = Ops.ins ~regs:[ vreg (-2) ] a "SUB" [ b ] in
  equal (list int) [ 12; 17 ] (stored [ a; b; d ] [ d; a ])

(* Choices that are apart, or all among the others', two by two. *)
let nested = [ [ 0 ]; [ 1 ]; [ 0; 1 ]; [ 2 ]; [ 3; 2 ]; [ 2; 0; 3; 1 ] ]
let are_among choices within = List.for_all (Fun.flip List.mem within) choices

(* Whether registers of these choices can all be apart. *)
let is_enough taken =
  let holds within =
    List.length (List.filter (Fun.flip are_among within) taken)
    <= List.length within
  in
  List.for_all holds nested

let finds_registers =
  let choices = Gen.of_list ~pp:(Testable.pp (list int)) nested in
  let operands = Gen.list ~size:(Gen.int_range 1 4) choices in
  let regs = List.map Isa.reg in
  let make k choices = made ~choices:(regs choices) (-1 - k) (k + 10) in
  group "registers of nested choices"
    [
      prop "operands are each in one of theirs" operands (fun taken ->
          assume (is_enough taken);
          let xs = List.mapi make taken in
          let all =
            Ops.ins ~regs:[ vreg (-9) ] (List.hd xs) "STACK" (List.tl xs)
          in
          let write = Ops.ins ~dtype:Void output "st" [ all ] in
          let after = allocated { few with general = 5 } in
          let n = List.length xs in
          equal (list int)
            (List.init n (fun k -> k + 10))
            (last_stored n (after ((output :: xs) @ [ all; write ]))));
      prop "results are each in one of theirs"
        (Gen.quad choices choices choices choices) (fun (a, b, q, r) ->
          let meets = List.exists (Fun.flip List.mem q) in
          let others = List.filter meets [ b; r ] in
          assume (is_enough [ a; b ] && is_enough [ q; r ]);
          assume (List.length q > List.length others);
          let xs = [ make 0 a; make 1 b ] in
          let regs =
            [ vreg ~choices:(regs q) (-8); vreg ~choices:(regs r) (-9) ]
          in
          let q = Ops.ins ~regs (List.hd xs) "div" (List.tl xs) in
          equal (list int) [ 0; 10; 11 ] (stored (xs @ [ q ]) (q :: xs)));
    ]

(* Runs

   A register of several units, made of singles in turn by a join or written by
   one instruction, read whole or a unit at a time. *)

let general n = List.init n Isa.reg

(* The runs of [w] of the first [n] integer registers. *)
let runs_of n w = Toy.aligned w (general n)
let store_of x = Ops.ins ~dtype:Void output "st" [ x ]

(* Every value that [lines], after the output, stores, allocated by [isa]. *)
let all_stored ?(isa = Toy.isa few) lines =
  let before, after =
    Allocation.allocate ~sets_flags:Toy.sets_flags isa (output :: lines)
  in
  equal (list store) (Toy.run before) (Toy.run after);
  last_stored (List.length (Toy.run after)) after

let run_of slot choices xs =
  Isa.join Int32 ~reg:(Isa.vreg slot Int32 choices) xs

(* A physical run that an instruction writes is read a unit at a time. *)
let physical_run () =
  let a = made (-1) 3 and b = made (-2) 4 in
  let p = Toy.ins ~lanes:2 ~regs:[ Isa.reg ~units:2 0 ] a "STACK" [ b ] in
  equal (list int) [ 4; 3; 3; 4 ]
    (all_stored
       [ a; b; p; store_of (Isa.part p 1); store_of (Isa.part p 0); store_of p ])

(* An instruction writes two units of a run, one of them read by no line. They
   go together, where neither puts a value out. *)
let two_of_a_run () =
  let kept = Isa.reg 1 and x = made (-1) 1 in
  let run = Isa.vreg (-2) Int32 (runs_of 12 4) in
  let both = [ Isa.part run 3; Isa.part run 1 ] in
  let sum = Ops.ins ~regs:both x "ADD" [ i32 2 ] in
  let _, after =
    Allocation.allocate ~sets_flags:Toy.sets_flags
      (Toy.isa { few with general = 12 })
      [ kept; output; x; sum; store_of sum; store_of kept ]
  in
  equal int 0 (count "spill" after)

(* A physical run on a line of its own holds its value from there. *)
let own_run () =
  let r = Isa.reg ~units:2 2 in
  let before, after =
    Allocation.allocate ~sets_flags:Toy.sets_flags (Toy.isa few)
      [
        r; output; store_of (Isa.part r 1); store_of (Isa.part r 0); store_of r;
      ]
  in
  equal (list store) (Toy.run before) (Toy.run after);
  equal (list int) [ 1003; 1002; 1002; 1003 ] (last_stored 4 after)

(* A run written over its first operand, which is read after it, is moved a unit
   at a time. *)
let over_first_run () =
  let m = { few with general = 5 } in
  let a = made (-2) 3 and b = made (-3) 4 in
  let reg slot = Isa.vreg slot Int32 (runs_of 4 2) in
  let x = Toy.ins ~lanes:2 ~regs:[ reg (-1) ] a "STACK" [ b ] in
  let r = Toy.ins ~lanes:2 ~regs:[ reg (-4) ] x "SUB" [ x ] in
  equal (list int) [ 0; 0; 3 ]
    (all_stored ~isa:(Toy.isa m)
       [ a; b; x; r; store_of r; store_of (Isa.part x 0) ])

(* Two singles that each join a run of one place, both read by one line before
   they join, which has no form that reads memory: they fit only where neither
   becomes part of its run. *)
let joins_that_fit () =
  let m = { few with general = 6 } in
  let six = general 6 and pair = [ Isa.reg ~units:2 0 ] in
  let one = made ~choices:six (-1) 1 in
  let x = Ops.ins ~regs:[ Isa.vreg (-2) Int32 six ] one "ADD" [ i32 2 ] in
  let y = Ops.ins ~regs:[ Isa.vreg (-3) Int32 six ] one "ADD" [ i32 3 ] in
  let most = Ops.ins ~regs:[ Isa.vreg (-4) Int32 six ] x "MAX" [ y ] in
  let p = run_of (-5) pair [ x; x ] and q = run_of (-6) pair [ y; y ] in
  equal (list int) [ 4; 3; 3; 4; 4 ]
    (all_stored ~isa:(Toy.isa m)
       [ one; x; y; most; store_of most; p; store_of p; q; store_of q ])

(* A run of four from units of two pairs, and a half of it joined in turn. *)
let quad_of_pairs () =
  let m = { few with general = 8 } in
  let a = made ~choices:(general 8) (-1) 1
  and b = made ~choices:(general 8) (-2) 2 in
  let p = run_of (-3) (runs_of 8 2) [ a; b ] in
  let quad = Isa.vreg (-4) Int32 (runs_of 8 4) in
  let half = Isa.part ~units:2 quad 2 in
  let low = Isa.copy ~reg:(Isa.part ~units:2 quad 0) p in
  let high = Isa.join Int32 ~reg:half [ b; a ] in
  let whole = Ops.after (Ops.cast quad Int32) [ low; high ] in
  equal (list int) [ 1; 2; 2; 1 ]
    (all_stored ~isa:(Toy.isa m) [ a; b; p; low; high; store_of whole ])

(* A value moved again and again in a loop of a file that overflows nowhere. *)
let moved_in_loop () =
  let o = { Toy.predicates = 0; scalars = 0; tokens = 8 } in
  let tokens = Toy.tokens o in
  let x = made (-2) 3 and i = Ops.range (Int 2) [ 0 ] in
  let t = Ops.ins ~regs:[ vreg ~choices:tokens (-1) ] x "ADD" [ i32 1 ] in
  let moved = Ops.ins ~regs:[ vreg ~choices:tokens (-1) ] t "away" [ t ] in
  let lines =
    [ output; x; t; i; moved; Ops.end_ (Ops.v Op.Noop) [ i ]; store_of moved ]
  in
  raises_match
    (Exn.invalid_arg
       ~sub:"line 5 of a list ends a loop whose ways out leave a register")
    (fun () ->
      Regalloc.allocate ~threads:1 (Toy.with_others o few)
        (Isa.linear_ctx lines) lines)

(* The machine whose predicates overflow into integers. *)
let with_predicates o =
  let isa = Toy.with_others o few in
  let general : Isa.file = { registers = general 4; overflow = Frame } in
  let predicates : Isa.file =
    { registers = Toy.predicates o; overflow = Into general }
  in
  { isa with files = Fun.const [ predicates; general ] }

(* A predicate kept in an integer buffer, set again in a loop. *)
let predicate_in_buffer () =
  let o = { Toy.predicates = 2; scalars = 0; tokens = 0 } in
  let p k = vreg ~choices:(Toy.predicates o) k in
  let x = made (-1) 1 in
  let make k = Ops.ins ~regs:[ p (-2 - k) ] x "ADD" [ i32 k ] in
  let ps = List.init 3 make in
  let kept = Isa.vreg (-9) Int32 (general 4) in
  let keep p = Isa.copy ~reg:kept p in
  let trip _ = [ store_of kept; keep (List.nth ps 2) ] in
  let lines =
    ((x :: ps) @ [ keep (List.hd ps) ])
    @ Toy.counted few ~id:(-10) 2 trip
    @ List.map store_of (kept :: ps)
  in
  equal (list int) [ 1; 3; 3; 1; 2; 3 ]
    (all_stored ~isa:(with_predicates o) lines)

(* A run whose first unit is filled where another operand holds the place it
   left: the run moves, and its second unit with it. [x] keeps out of the run's
   first place. *)
let run_moves () =
  let at k = Isa.vreg k Int32 (general 6) in
  let x = made ~choices:[ Isa.reg 4; Isa.reg 5 ] (-1) 1 in
  let a = Ops.ins ~regs:[ at (-2) ] x "ADD" [ i32 0 ] in
  let b = Ops.ins ~regs:[ at (-3) ] x "ADD" [ i32 1 ] in
  let p = run_of (-4) [ Isa.reg ~units:2 0; Isa.reg ~units:2 2 ] [ a; b ] in
  let y =
    Ops.ins ~regs:[ Isa.vreg (-5) Int32 [ Isa.reg 0 ] ] x "ADD" [ i32 4 ]
  in
  let z = Ops.ins ~regs:[ at (-6) ] y "ADD" [ Isa.part p 0 ] in
  equal (list int) [ 6; 1; 2 ]
    (all_stored
       ~isa:(Toy.isa { few with general = 6 })
       [ x; a; b; p; y; z; store_of z; store_of p ])

(* A value evicted before a loop whose trips read it is filled once, before the
   loop starts, and never in it. *)
let filled_before_loop () =
  let at k = Isa.vreg k Int32 (general 4) in
  let one = made (-1) 1 in
  let x = Ops.ins ~regs:[ at (-2) ] one "ADD" [ i32 1 ] in
  let other k = Ops.ins ~regs:[ at (-3 - k) ] one "ADD" [ i32 (k + 3) ] in
  let others = List.init 4 other in
  let machine = { few with general = 4 } in
  let trip i =
    let z = Ops.ins ~regs:[ at (-7) ] x "ADD" [ i ] in
    [ z; store_of z ]
  in
  let lines =
    (output :: one :: x :: others)
    @ List.map store_of others
    @ Toy.counted machine ~id:(-8) 2 trip
  in
  let _, after =
    Allocation.allocate ~sets_flags:Toy.sets_flags (Toy.isa machine) lines
  in
  let index p = Option.get (List.find_index p after) in
  let start = index Isa.is_label
  and last = index (fun u -> Isa.code u = Some "jne") in
  let in_loop k u = k > start && k < last && Isa.code u = Some "fill" in
  equal int 0 (List.length (List.filteri in_loop after))

(* A loop left at its end alone runs once at least: a register that it writes
   before it reads is free on the lines before it. *)
let written_every_trip () =
  let sum k x y =
    Ops.ins ~regs:[ vreg ~choices:(general 4) k ] x "ADD" [ i32 y ]
  in
  let one = made (-1) 1 in
  let early = sum (-2) one 1 and kept = sum (-3) one 2 in
  let passing = sum (-4) one 3 and late = sum (-2) kept 4 in
  let i = Ops.range (Int 2) [ 0 ] in
  let lines =
    [ output; one; early; kept; passing; store_of passing; store_of one ]
    @ [ i; late; Ops.end_ (Ops.v Op.Noop) [ i ]; store_of late; store_of kept ]
  in
  let isa = Toy.isa { few with general = 4 } in
  let after = Regalloc.allocate ~threads:1 isa (Isa.linear_ctx lines) lines in
  equal int 0 (count "spill" after + count "fill" after)

(* A register of which a file holds some choices in part and none whole. *)
let no_whole_choice () =
  let quads = [ Isa.reg ~units:4 0; Isa.reg ~units:4 4 ] in
  let x =
    Toy.ins ~lanes:4 ~regs:[ Isa.vreg (-1) Int32 quads ] (i32 1) "imm" []
  in
  let lines = [ output; x; store_of x ] in
  raises_match
    (Exn.invalid_arg
       ~sub:
         "line 1 of a list writes a register that its file holds no choice of \
          whole") (fun () ->
      Regalloc.allocate ~threads:1
        (Toy.isa { few with general = 3 })
        (Isa.linear_ctx lines) lines)

(* Values of predicates that their file has no room for, through scalars into
   integers and the frame. *)
let through_files () =
  let o = { Toy.predicates = 2; scalars = 1; tokens = 0 } in
  let x = made (-1) 10 in
  let p k =
    Ops.ins
      ~regs:[ vreg ~choices:(Toy.predicates o) (-2 - k) ]
      x "ADD"
      [ i32 k ]
  in
  let ps = List.init 5 p in
  equal (list int) [ 10; 11; 12; 13; 14 ]
    (all_stored ~isa:(Toy.with_others o few) ((x :: ps) @ List.map store_of ps))

(* Two lines that differ only in which value of one predicate they read. *)
let same_but_for_time () =
  let o = { Toy.predicates = 1; scalars = 2; tokens = 0 } in
  let x = made (-1) 10 in
  let p k =
    Ops.ins
      ~regs:[ vreg ~choices:(Toy.predicates o) (-2 - k) ]
      x "ADD"
      [ i32 k ]
  in
  let p0 = p 0 and p1 = p 1 in
  let g0 = Ops.ins p0 "ADD" [ i32 5 ] and g1 = Ops.ins p1 "ADD" [ i32 5 ] in
  equal (list int) [ 15; 16 ]
    (all_stored ~isa:(Toy.with_others o few)
       [ x; p0; g0; p1; g1; store_of g0; store_of g1 ])

(* An instruction of constants that also writes a register of another file stays
   on its line, which the reader of that register needs. *)
let made_in_two_files () =
  let o = { Toy.predicates = 2; scalars = 0; tokens = 0 } in
  let isa = with_predicates o in
  let p = vreg ~choices:(Toy.predicates o) (-2) in
  let both = Ops.ins ~regs:[ vreg (-1); p ] (i32 5) "imm" [] in
  let lines =
    [ output; both; store_of both; store_of (Ops.after p [ both ]) ]
  in
  let after = Regalloc.allocate ~threads:1 isa (Isa.linear_ctx lines) lines in
  equal (list int) [ 2 ]
    (List.filter_map
       (fun u ->
         if Isa.code u = Some "imm" then Some (List.length (Isa.regs u))
         else None)
       after)

(* A line that reads a register of no file alone, which another line writes
   before the value is read, beside more values than registers. *)
let reads_what_changes () =
  let changes = Isa.reg 63 in
  let set n = Ops.ins ~regs:[ changes ] (i32 n) "imm" [] in
  let first = set 3 and second = set 9 in
  let x = Ops.ins ~regs:[ vreg (-1) ] changes "ADD" [ i32 0 ] in
  let others = List.init 4 (fun k -> made (-2 - k) (20 + k)) in
  equal (list int) [ 3; 20; 21; 22; 23 ]
    (stored ([ first; x; second ] @ others) (x :: others))

(* A register that holds [5], and [7] once a branch taken where [x] is not zero
   has written it, beside another result that takes its register. *)
let written_in_branch x =
  let m = { few with general = 6 } in
  let at k = Isa.vreg k Int32 (general 6) in
  let x = made (-1) x and v = Isa.vreg (-2) Int32 (general 6) in
  let five = Ops.ins ~regs:[ v ] x "ADD" [ i32 5 ] in
  let last = Isa.vreg (-3) Int32 [ Isa.reg 1 ] in
  let two = Ops.ins ~regs:[ v; last ] x "div" [ made (-5) 1 ] in
  let y = Ops.ins ~regs:[ at (-4) ] v "ADD" [ i32 0 ] in
  let lines =
    [ x; five; made (-5) 1 ]
    @ branch ~id:0 (unless_zero x) [ two; store_of (Ops.after last [ two ]) ]
    @ [ y; store_of y ]
  in
  all_stored ~isa:(Toy.isa m) lines

(* The predicate a branch's jump reads is filled before the branch, in a loop
   whose next trip finds every register where the first did. *)
let filled_for_jump () =
  let o = { Toy.predicates = 1; scalars = 0; tokens = 0 } in
  let p k = vreg ~choices:(Toy.predicates o) k in
  let isa = with_predicates o in
  let x = made (-1) 1 in
  let a = Ops.ins ~regs:[ p (-2) ] x "ADD" [ i32 0 ] in
  let b = Ops.ins ~regs:[ p (-3) ] a "ADD" [ i32 0 ] in
  let trip _ =
    (store_of b :: branch ~id:1 (unless_zero a) [ store_of b ]) @ [ store_of a ]
  in
  let lines = [ x; a; b ] @ Toy.counted few ~id:(-4) 3 trip in
  equal (list int) (List.init 9 (fun _ -> 1)) (all_stored ~isa lines)

(* What the lines up to a loop's jump out read is filled before the range, even
   where the first to be read could take the register of the last. *)
let filled_for_loop () =
  let value k n = made ~choices:(general n) (-1 - k) k in
  let first = value 0 2 and only = value 1 1 and other = value 2 3 in
  let range = Ops.range (Int 2) [ 0 ] in
  let exit = Ops.ins ~dtype:Void range "jz" [ only ] in
  let ahead = [ store_of first; store_of other; exit ] in
  let lines =
    [ output; first; only; other; range ]
    @ ahead
    @ [ Ops.end_ (Ops.v Op.Noop) [ range ]; store_of first ]
  in
  let isa = Toy.isa few in
  let after = Regalloc.allocate ~threads:1 isa (Isa.linear_ctx lines) lines in
  let rec past = function
    | u :: rest when u == range -> List.filteri (fun i _ -> i < 3) rest
    | _ :: rest -> past rest
    | [] -> []
  in
  let codes = List.map (fun u -> Option.get (Isa.code u)) in
  equal (list string) (codes ahead) (codes (past after))

let units_of_runs =
  group "runs"
    [
      test "a physical run written by an instruction is read by unit"
        physical_run;
      test "two results in one run go together" two_of_a_run;
      test "a physical run on a line of its own is read by unit" own_run;
      test "a run written over its first operand is moved to it by unit"
        over_first_run;
      test "singles that join runs of one place fit when they can"
        joins_that_fit;
      test "a run of four is made of pairs and a half joined" quad_of_pairs;
      test "a file that overflows nowhere refuses a value moved in a loop"
        moved_in_loop;
      test "values overflow through files into the frame" through_files;
      test "lines that read one register at two times are two values"
        same_but_for_time;
      test "a register its file holds in part alone is refused" no_whole_choice;
      test "an instruction of constants that writes two files is written once"
        made_in_two_files;
      test "a line that reads a register that changes is run once"
        reads_what_changes;
      test "a run that moves for one unit takes the others along" run_moves;
      test "a value a loop reads is filled before it" filled_before_loop;
      test "a predicate kept in an integer's register is a copy of the list's"
        predicate_in_buffer;
      cases "a register written before a branch and in it, read after"
        ~id:(fun (x, _) -> if x = 0 then "skipped" else "taken")
        [ (0, [ 5 ]); (7, [ 0; 7 ]) ]
        (fun (x, stored) -> equal (list int) stored (written_in_branch x));
      test "what the lines up to a loop's jump out read is filled before it"
        filled_for_loop;
      test "what a branch's jump reads is filled before the branch"
        filled_for_jump;
    ]

(* Lists of runs

   Singles, some of two registers alone, joined into runs of 1 to 4, written
   over their first operand, read whole and by unit, written in place by unit,
   physical runs in an instruction's registers and on a line of their own; in
   loops, whose test may read a unit of a run, and in branches, whose jump may
   read a register, both of which write runs that are read after them. Several
   lines may leave a loop, some of them in branches. On a machine of other
   files, predicates that overflow through scalars into integers, and copies of
   the list's own from file to file. An instruction names what it reads as
   [instr] does. *)

type run_instr =
  | Single of int * bool (* in two registers alone if [true] *)
  | Join of int list
  | Sub_runs of int * int (* over its first, another of its width *)
  | Unit of int * int
  | Into of int * int * int (* a single into a unit of a run *)
  | Fixed of int * int list
  | Store_run of int
  | Store of int
  | Store_own of int
  | Predicate of int
  | Copy_across of int * int (* into a register of the file so numbered *)
  | Run_loop of int * run_instr list
  | While of int * int * run_instr list
    (* as many trips as a unit of a run of four holds *)
  | Branch of int * bool * run_instr list
    (* over it where a value is zero, or on flags if [true] *)
  | Leave of int * int * bool
(* the loop so far out where a value is zero, a register written before if
   [true] *)

let rec pp_run ppf = function
  | Single (n, alone) -> Format.fprintf ppf "Single (%d, %b)" n alone
  | Join is ->
      Format.fprintf ppf "Join [%s]"
        (String.concat "; " (List.map string_of_int is))
  | Sub_runs (a, b) -> Format.fprintf ppf "Sub_runs (%d, %d)" a b
  | Unit (a, k) -> Format.fprintf ppf "Unit (%d, %d)" a k
  | Into (x, a, k) -> Format.fprintf ppf "Into (%d, %d, %d)" x a k
  | Fixed (p, is) ->
      Format.fprintf ppf "Fixed (%d, [%s])" p
        (String.concat "; " (List.map string_of_int is))
  | Store_run a -> Format.fprintf ppf "Store_run %d" a
  | Store a -> Format.fprintf ppf "Store %d" a
  | Store_own k -> Format.fprintf ppf "Store_own %d" k
  | Predicate a -> Format.fprintf ppf "Predicate %d" a
  | Copy_across (a, f) -> Format.fprintf ppf "Copy_across (%d, %d)" a f
  | Run_loop (n, body) ->
      Format.fprintf ppf "@[<hv 2>Run_loop (%d, %a)@]" n pp_runs body
  | While (a, k, body) ->
      Format.fprintf ppf "@[<hv 2>While (%d, %d, %a)@]" a k pp_runs body
  | Branch (a, flags, body) ->
      Format.fprintf ppf "@[<hv 2>Branch (%d, %b, %a)@]" a flags pp_runs body
  | Leave (a, k, late) -> Format.fprintf ppf "Leave (%d, %d, %b)" a k late

and pp_runs ppf nest =
  Format.fprintf ppf "@[<hv>[%a]@]"
    (Format.pp_print_list
       ~pp_sep:(fun ppf () -> Format.fprintf ppf ";@ ")
       pp_run)
    nest

(* A run as its readers name it, the register its units are written by, and its
   width. *)
type run = { value : Ops.t; register : Ops.t; width : int; fixed : int option }

(* [alone] holds the singles of two registers, those of predicates and of
   scalars, of which a line reads at most two, so that it can always be
   allocated: a third goes as [one]. *)
type run_scope = {
  singles : Ops.t list;
  alone : Ops.t list;
  one : Ops.t;
  runs : run list;
  loops : Ops.t list; (* the ranges around, the innermost first *)
}

let readable s xs =
  let k = ref 0 in
  let read x =
    if not (List.memq x s.alone) then x
    else begin
      incr k;
      if !k > 2 then s.one else x
    end
  in
  List.map read xs

(* The machine a list is made for: its integer units, and the files beside
   them. *)
type files = { units : int; others : Ops.t list list }

let rec run_instr b files ~own s = function
  | Single (n, alone) ->
      let at = 2 * (abs n mod (files.units / 2)) in
      let choices =
        if alone then [ Isa.reg at; Isa.reg (at + 1) ] else general files.units
      in
      let x =
        Ops.ins
          ~regs:[ Isa.vreg (-next b) Int32 choices ]
          (anew b (nth s.singles (abs n)))
          "ADD"
          [ i32 n ]
      in
      let x = line b x in
      let alone = if alone then x :: s.alone else s.alone in
      { s with singles = x :: s.singles; alone }
  | Join is ->
      let xs = List.map (nth s.singles) is in
      { s with runs = joined b files xs :: s.runs }
  | Sub_runs (i, j) ->
      let r = nth s.runs i in
      let same = List.filter (fun r' -> r'.width = r.width) s.runs in
      (* Two physical runs at one place cannot be read together. *)
      let r' = nth same j in
      let r' = if Option.is_some r.fixed && r.fixed = r'.fixed then r else r' in
      let choices = runs_of files.units r.width in
      let register = Isa.vreg (-next b) Int32 choices in
      let value =
        line b
          (Toy.ins ~lanes:r.width ~regs:[ register ] (anew b r.value) "SUB"
             [ r'.value ])
      in
      {
        s with
        runs = { value; register; width = r.width; fixed = None } :: s.runs;
      }
  | Unit (i, k) ->
      let r = nth s.runs i in
      let x = ins b (Isa.part r.value (k mod r.width)) "ADD" [ imm b 0 ] in
      { s with singles = x :: s.singles }
  | Into (x, i, k) ->
      let r = nth s.runs i in
      let at = Isa.part r.register (k mod r.width) in
      ignore
        (line b
           (Ops.ins ~regs:[ at ] (anew b (nth s.singles x)) "ADD" [ i32 1 ]));
      s
  | Fixed (p, is) ->
      let width = List.length is in
      (* At either end, so that any other run fits beside it. *)
      let at = if p mod 2 = 0 then 0 else files.units - Isa.block width in
      let register = Isa.reg ~units:width at in
      let xs = List.map (anew b) (readable s (List.map (nth s.singles) is)) in
      let value =
        line b
          (Toy.ins ~lanes:width ~regs:[ register ] (List.hd xs) "STACK"
             (List.tl xs))
      in
      { s with runs = { value; register; width; fixed = Some at } :: s.runs }
  | Store_run i ->
      write b "st" (nth s.runs i).value;
      s
  | Store i ->
      write b "st" (nth s.singles i);
      s
  | Store_own k ->
      let n = Isa.units own in
      let k = k mod (n + 1) in
      write b "st" (if k = n then own else Isa.part own k);
      s
  | Predicate i ->
      (* three at once, one more than a machine of other files holds, each read
         by a line that says nothing else of its own *)
      let choices =
        match files.others with [] -> general files.units | p :: _ -> p
      in
      let make k =
        let reg = Isa.vreg (-next b) Int32 choices in
        line b
          (Ops.ins ~regs:[ reg ] (anew b (nth s.singles i)) "ADD" [ i32 k ])
      in
      let read x = line b (Ops.ins x "ADD" [ i32 1 ]) in
      let both k =
        let x = make k in
        (x, read x)
      in
      let xs, reads = List.split (List.map both [ 2; 3; 4 ]) in
      List.iter (write b "st") (xs @ reads);
      let alone = if files.others = [] then s.alone else xs @ s.alone in
      { s with singles = xs @ s.singles; alone }
  | Copy_across (i, f) ->
      let all = general files.units in
      let choices = nth (files.others @ [ all ]) f in
      let reg = Isa.vreg (-next b) Int32 choices in
      let x = line b (Isa.copy ~reg (anew b (nth s.singles i))) in
      let alone = if choices == all then s.alone else x :: s.alone in
      { s with singles = x :: s.singles; alone }
  | Run_loop (n, body) -> looped b files ~own s (i32 n) body
  | While (i, k, body) ->
      let trips = ins b (nth s.singles i) "AND" [ imm b 3 ] in
      let unit j = if j = k mod 4 then trips else s.one in
      let run = joined b files (List.init 4 unit) in
      ignore (looped b files ~own s (Isa.part run.value (k mod 4)) body);
      write b "st" run.value;
      s
  | Branch (i, on_flags, body) ->
      let x = nth s.singles i in
      let jump = if on_flags then below x 3 else unless_zero x in
      ignore
        (in_branch b jump (fun () ->
             List.fold_left (run_instr b files ~own) s body));
      s
  | Leave (_, _, _) when s.loops = [] -> s
  | Leave (i, k, late) ->
      if late then ignore (imm b 1);
      ignore (line b (Toy.leave (nth s.loops k) (nth s.singles i)));
      s

and joined b files xs =
  let width = List.length xs in
  let register = Isa.vreg (-next b) Int32 (runs_of files.units width) in
  let value = line b (Isa.join Int32 ~reg:register (List.map (anew b) xs)) in
  { value; register; width; fixed = None }

and looped b files ~own s bound body =
  let trip loop _ =
    (* The lines up to a jump out find registers as one line does. *)
    let singles = readable s s.singles in
    let inside = { s with singles; loops = loop :: s.loops } in
    ignore (List.fold_left (run_instr b files ~own) inside body)
  in
  counted b bound trip;
  s

(* The list of [instrs], after a physical run of [own] units on its own line,
   and stores of the last runs it made outside loops and branches. *)
let runs_list machine files (own, instrs) =
  let b = { machine; output; lines = []; made = 0; buffers = [] } in
  let width = 1 + (abs own mod 3) in
  let own = Isa.reg ~units:width (Isa.block width * (abs own mod 2)) in
  ignore (line b own);
  ignore (line b output);
  let one = imm b 1 in
  let s =
    {
      singles = [ one ];
      alone = [];
      one;
      runs = [ joined b files [ one; one ] ];
      loops = [];
    }
  in
  let s = List.fold_left (run_instr b files ~own) s instrs in
  List.iter (fun r -> write b "st" r.value) (List.take 3 s.runs);
  List.rev b.lines

let indices n = Gen.list ~size:(Gen.int_range 1 n) index

let run_instrs =
  let open Gen in
  [
    (4, map (fun (n, alone) -> Single (n, alone)) (pair (int_range (-9) 9) bool));
    (5, map (fun is -> Join is) (indices 4));
    (3, map (fun (a, b) -> Sub_runs (a, b)) (pair index index));
    (3, map (fun (a, k) -> Unit (a, k)) (pair index index));
    (2, map (fun (x, a, k) -> Into (x, a, k)) (triple index index index));
    (2, map (fun (p, is) -> Fixed (p, is)) (pair index (indices 4)));
    (3, map (fun a -> Store_run a) index);
    (2, map (fun a -> Store a) index);
    (1, map (fun k -> Store_own k) index);
    (2, map (fun a -> Predicate a) index);
    (2, map (fun (a, f) -> Copy_across (a, f)) (pair index index));
  ]

(* The first lines of a loop, which write no register but before a jump out that
   is late. *)
let head =
  let open Gen in
  let store = (3, map (fun a -> Store a) index) in
  let out = frequency [ (5, constant 0); (1, constant 1) ] in
  let late = frequency [ (9, constant false); (1, constant true) ] in
  let leave =
    (3, map (fun (a, k, l) -> Leave (a, k, l)) (triple index out late))
  in
  let lines n = list ~size:(int_range 0 n) in
  let branch =
    map
      (fun (a, flags, b) -> Branch (a, flags, b))
      (triple index bool (lines 2 (frequency [ store; leave ])))
  in
  lines 3 (frequency [ store; leave; (2, branch) ])

let rec run_body depth =
  let within gen make =
    Gen.map (fun (x, b) -> make x b) (Gen.pair gen (run_body (depth - 1)))
  in
  let loops () =
    [
      ( 3,
        within
          (Gen.pair (Gen.int_range 0 2) head)
          (fun (n, head) b -> Run_loop (n, head @ b)) );
      (2, within (Gen.pair index index) (fun (a, k) b -> While (a, k, b)));
      ( 3,
        within (Gen.pair index Gen.bool) (fun (a, flags) b ->
            Branch (a, flags, b)) );
    ]
  in
  let instrs = if depth = 0 then run_instrs else loops () @ run_instrs in
  Gen.list ~size:(Gen.int_range 0 10) (Gen.frequency instrs)

let run_nests =
  Gen.with_pp
    (fun ppf (own, nest) -> Format.fprintf ppf "(%d, %a)" own pp_runs nest)
    (Gen.pair index (run_body 2))

let rec mentions p = function
  | (Run_loop (_, body) | While (_, _, body) | Branch (_, _, body)) as i ->
      p i || List.exists (mentions p) body
  | i -> p i

(* Whether a move of [lines] goes from slot [from] to one below [into]. *)
let moves ~from ~into lines =
  let slot r = (Ops.param_arg_of r).slot in
  let is_move u =
    Isa.code u = Some "mov"
    &&
    match (Isa.regs u, Isa.vdef (List.hd (Ops.src_without_body u))) with
    | [ d ], Some s -> slot s = from && slot d < into
    | _ -> false
  in
  List.exists is_move lines

(* The loops that each jump out of [lines] leaves, with whether a line of the
   loop before the jump writes a register. *)
let left isa lines =
  let writes u = Ops.is Op.Call u && Isa.defined isa u <> [] in
  let rec into range written = function
    | u :: _ when u == range -> written
    | u :: above -> into range (written || writes u) above
    | [] -> written
  in
  let rec go above = function
    | [] -> []
    | u :: rest when Isa.code u = Some "jz" ->
        let range = List.nth (Ops.src_without_body u) 2 in
        (range, into range false above) :: go (u :: above) rest
    | u :: rest -> go (u :: above) rest
  in
  go [] lines

(* A loop that a line leaves before and after another reads a value whose fill
   would take the register of one read on the first way out. *)
let filled_between_jumps =
  let first = [ Leave (1, 0, false); Store 0; Leave (0, 0, false) ] in
  let loop = Run_loop (0, first @ [ Sub_runs (0, 0) ]) in
  (0, [ Run_loop (0, [ Store_own 0; Single (7, true); loop ]) ])

(* A run is written in part where one that was computed over it still has a unit
   beside, so that it stays there though another place is free. *)
let written_beside =
  let sum =
    [ Sub_runs (0, 0); Single (2, true); Into (0, 1, 0); Unit (0, 4) ]
  in
  let body =
    [ Join [ 0; 0; 0 ]; Branch (0, false, sum @ [ Single (1, false) ]) ]
  in
  (0, [ Join [ 0 ]; Run_loop (0, body) ])

let runs_compute_the_same name machine ?(isa = Toy.isa machine) files =
  prop name ~count:300 ~examples:[ filled_between_jumps; written_beside ]
    run_nests (fun (own, nest) ->
      let lines = runs_list machine files (own, nest) in
      let left = left isa lines in
      let is_late = List.exists snd left in
      let ranges = List.map fst left in
      let is_twice r = List.length (List.filter (( == ) r) ranges) > 1 in
      cover "a loop left after a line that writes" is_late;
      cover "a loop that several lines leave"
        ((not is_late) && List.exists is_twice ranges);
      let has p = List.exists (mentions p) nest in
      let is_leave = function Leave _ -> true | _ -> false in
      cover "a loop left in a branch"
        ((not is_late)
        && has (function
          | Run_loop (_, body) ->
              List.exists
                (function
                  | Branch (_, _, b) -> List.exists is_leave b | _ -> false)
                body
          | _ -> false));
      if is_late then
        raises_match
          (Exn.invalid_arg ~sub:"writes a register before a jump out of a loop")
          (fun () -> Allocation.allocate ~sets_flags:Toy.sets_flags isa lines)
      else
        let before, after =
          Allocation.allocate ~sets_flags:Toy.sets_flags isa lines
        in
        equal (list store) (Toy.run before) (Toy.run after);
        cover "a run of three or four"
          (has (function Join is -> List.length is >= 3 | _ -> false));
        cover "a run written over its first"
          (has (function Sub_runs _ -> true | _ -> false));
        cover "a physical run" (has (function Fixed _ -> true | _ -> false));
        cover "a run written before a loop and in it"
          (has (function
            | Run_loop (_, body) | While (_, _, body) ->
                List.exists (function Into _ -> true | _ -> false) body
            | _ -> false));
        cover "a run written before a branch and in it"
          (has (function
            | Branch (_, _, body) ->
                List.exists (function Into _ -> true | _ -> false) body
            | _ -> false));
        cover "a loop that a unit of a run tests"
          (has (function While _ -> true | _ -> false));
        cover "fills" (count "fill" after > 0);
        if files.others <> [] then
          cover "a predicate through scalars into integers"
            (moves ~from:72 ~into:files.units after))

let runs_law =
  let o = { Toy.predicates = 2; scalars = 2; tokens = 0 } in
  let few = { few with general = 12 } and more = { few with general = 20 } in
  group "lists of runs"
    [
      runs_compute_the_same "a list of runs computes the same in few registers"
        few
        { units = 12; others = [] };
      runs_compute_the_same "a list of runs computes the same in more registers"
        more
        { units = 20; others = [] };
      runs_compute_the_same "a list of runs through files computes the same" few
        ~isa:(Toy.with_others o few)
        { units = 12; others = [ Toy.predicates o; Toy.scalars o ] };
    ]

(* Lists refused *)

let refused name ~sub lines =
  test name (fun () ->
      raises_match (Exn.invalid_arg ~sub) (fun () ->
          Regalloc.allocate ~threads:1 (Toy.isa few) (Isa.linear_ctx lines)
            lines))

let refusals =
  group "refuses"
    [
      refused "a virtual register no line writes" ~sub:"line 0"
        [ Ops.ins ~regs:[ vreg (-2) ] (made (-1) 1) "NEG" [] ];
      (let i = Ops.range (Int 2) [ 0 ] and x = made (-1) 1 in
       let count = made (-3) 1 in
       let leave = Ops.ins ~dtype:Void i "jz" [ count ] in
       let read = Ops.ins ~regs:[ vreg (-2) ] x "NEG" [] in
       refused "a register written in a loop alone that may run no trip"
         ~sub:"line 3"
         [ count; i; leave; x; Ops.end_ (Ops.v Op.Noop) [ i ]; read ]);
      (let x n = made ~choices:[ Isa.reg 1 ] n n in
       refused "two operands that take one register alone" ~sub:"line 2"
         [
           x (-1); x (-2); Ops.ins ~regs:[ vreg (-3) ] (x (-1)) "MAX" [ x (-2) ];
         ]);
      refused "a range no line ends" ~sub:"line 0" [ Ops.range (Int 2) [ 0 ] ];
      (let r = Ops.range (Int 2) [ 0 ] and x = made (-1) 1 in
       refused "a loop that ends on a line that reads a register" ~sub:"line 2"
         [ x; r; Ops.ins ~dtype:Void r "jne" [ x ] ]);
      (let r = Ops.range (Int 2) [ 0 ] and x = made (-1) 1 in
       let leave = Ops.ins ~dtype:Void r "jz" [ x ] in
       refused "a loop left after a line that writes a register" ~sub:"line 2"
         [ x; r; made (-2) 1; leave; Ops.end_ (Ops.v Op.Noop) [ r ] ]);
      (let r = Ops.range (Int 2) [ 0 ] and x = made (-1) 1 in
       let leave = Ops.ins ~dtype:Void r "jz" [ x ] in
       let start = Ops.v Op.If ~src:[ Ops.v Op.Noop ] in
       refused "a loop left after a branch that writes a register" ~sub:"line 3"
         [
           x;
           r;
           start;
           made (-2) 1;
           Ops.v Op.Endif ~src:[ start ];
           leave;
           Ops.end_ (Ops.v Op.Noop) [ r ];
         ]);
      (let pair = Isa.vreg (-2) Int32 (runs_of 4 2) in
       let low = Ops.ins ~regs:[ Isa.part pair 0 ] (made (-1) 1) "NEG" [] in
       refused "a run read whole and written in part" ~sub:"line 2"
         [ made (-1) 1; low; store_of (Ops.after pair [ low ]) ]);
      (let pair = Isa.vreg (-2) Int32 (runs_of 4 2) in
       let x = Ops.ins ~regs:[ pair ] (made (-1) 1) "NEG" [] in
       refused "a part past its register" ~sub:"line 2"
         [ made (-1) 1; x; store_of (Isa.part (Option.get (Isa.vdef x)) 2) ]);
    ]

let values =
  group "values"
    [
      runs_the_same "a list computes the same in few registers" few;
      runs_the_same "a list computes the same in many registers" many;
      cases "a register evicted before a loop that stores it, read after"
        ~id:(fun (trips, _) -> Printf.sprintf "%d trips" trips)
        [ (0, 5); (1, 7); (2, 7) ]
        (fun (trips, expected) -> read_after_loop trips expected);
      test "a constant is made again where it left its register" remade;
      test "a result of one choice leaves another elsewhere" one_result_fixed;
      test "a result of one choice moves another out of its register"
        fixed_result_moves_one;
      test "a register written over a first operand and read as another"
        over_its_second;
      finds_registers;
    ]

let registers =
  group "registers"
    [
      fits;
      in_place "a sum whose step writes over it stays in its register" fma 15;
      in_place "a sum of two steps stays in its register" ~steps:24 fmas 15;
      in_place "a sum of two steps stays in its register, others free" ~steps:24
        fmas 31;
      cases "a sum whose first step writes any register stays in its own"
        ~id:(Printf.sprintf "%d registers") [ 16; 31 ] (fun vector ->
          stays_in_place ~steps:24 add_fma vector);
      cases "a sum whose middle step writes any register stays in its own"
        ~id:(Printf.sprintf "%d registers") [ 16; 31 ] (fun vector ->
          stays_in_place ~steps:36 fma_add_fma vector);
      in_place "a sum whose step writes any register stays in its own" add 16;
      test "a loop fills nothing that its trips evict unread" filled_once;
      test "a register that every trip writes first is free before the loop"
        written_every_trip;
    ]

let () =
  exit
    (run "Tolk.Regalloc"
       [ values; registers; units_of_runs; runs_law; refusals ])
