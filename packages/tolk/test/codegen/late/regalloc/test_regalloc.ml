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
      let r = Ops.range ~dtype:Int32 (Sym bound) [ next b ] in
      ignore (line b r);
      ignore (nest b { s with ints = r :: s.ints } body);
      ignore (line b (Ops.end_ (Ops.v Op.Noop) [ r ]));
      s
  | Repeat (trips, body) ->
      let count = start b 1 (imm b 0) in
      let r = line b (Ops.loop (next b)) in
      let last = start b 1 (List.hd (nest b s body).ints) in
      let counted = ins b (get b count) "ADD" [ imm b 1 ] in
      set b count counted;
      let again = line b (Toy.cmp (anew b counted) (i32 trips)) in
      ignore (line b (Ops.ins ~dtype:Void r "jne" [ again ]));
      { s with sums = last :: s.sums }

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
  let before, after = Allocation.allocate (Toy.isa machine) lines in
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
      cover ~share:0.05 "an operand in a slot"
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
      | Op.End -> close i (Ops.nth u 1)
      | Op.Call ->
          if not (Isa.is_label u) then List.iter (close i) (Ops.src u);
          List.iter (mention i)
            (List.filter_map Isa.vdef (Ops.src_without_body u));
          List.iter (mention i) (List.filter_map name (registers u))
      | _ -> ())
    lines;
  let is_vector r =
    let is_r d = name d = Some r in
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
      let before, _ = Allocation.allocate (Toy.isa many) (list_of many nest) in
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
  let r = line b (Ops.range ~dtype:Int32 (Int 3) [ next b ]) in
  let vectors =
    List.init 2 (fun _ -> ins b ~lanes r "STACK" (List.init 3 (fun _ -> r)))
  in
  let rows = List.init (sums / 2) Fun.id in
  List.iter
    (fun row ->
      let x = ins b ~lanes r "STACK" (List.init 3 (fun _ -> r)) in
      List.iteri
        (fun i v ->
          let buf = List.nth bufs ((2 * row) + i) in
          set b buf (step b (get b buf) v x))
        vectors)
    rows;
  ignore (line b (Ops.end_ (Ops.v Op.Noop) [ r ]));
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
    | u :: rest when Ops.is Op.End u -> go found false rest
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
  let is_in_trip u = Isa.code u <> Some "jmp" in
  let loop =
    List.take_while is_in_trip (in_loop (allocated few (list_of few nest)))
  in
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

(* Lists refused *)

let refused name ~sub lines =
  test name (fun () ->
      raises_match (Exn.invalid_arg ~sub) (fun () ->
          Regalloc.allocate (Toy.isa few) (Isa.linear_ctx lines) lines))

let refusals =
  group "refuses"
    [
      refused "a virtual register no line writes" ~sub:"line 0"
        [ Ops.ins ~regs:[ vreg (-2) ] (made (-1) 1) "NEG" [] ];
      (let i = Ops.range (Int 2) [ 0 ] and x = made (-1) 1 in
       let read = Ops.ins ~regs:[ vreg (-2) ] x "NEG" [] in
       refused "a register written in a loop alone and read after it"
         ~sub:"line 1"
         [ i; x; Ops.end_ (Ops.v Op.Noop) [ i ]; read ]);
      (let x n = made ~choices:[ Isa.reg 1 ] n n in
       refused "two operands that take one register alone" ~sub:"line 2"
         [
           x (-1); x (-2); Ops.ins ~regs:[ vreg (-3) ] (x (-1)) "MAX" [ x (-2) ];
         ]);
      refused "a range no line ends" ~sub:"line 0" [ Ops.range (Int 2) [ 0 ] ];
      (let r = Ops.range (Int 2) [ 0 ] and x = made (-1) 1 in
       refused "a loop that ends on a line that reads a register" ~sub:"line 2"
         [ x; r; Ops.ins ~dtype:Void r "jne" [ x ] ]);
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
    ]

let () = exit (run "Tolk.Regalloc" [ values; registers; refusals ])
