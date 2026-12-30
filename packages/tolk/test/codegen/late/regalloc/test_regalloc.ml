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
  | Divide_across of int * int * bool
    (* its rest in the other file, and its quotient too if [true] and the file
       has two registers; the divisor is a value *)
  | Take of int (* a value of the other file *)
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
  | Divide_across (a, b, both) ->
      Format.fprintf ppf "Divide_across (%d, %d, %b)" a b both
  | Take a -> Format.fprintf ppf "Take %d" a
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
  across : Ops.t list; (* values of the other file *)
}

type builder = {
  machine : Toy.machine;
  output : Ops.t; (* the address every write stores at *)
  other : Ops.t list; (* the registers of the file beside the integers' *)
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

(* The jump back that ends the loop of the range [r], in a ready list. *)
let again r = Ops.ins ~dtype:Void r "jne" []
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

(* A loop of [bound] trips, or one, as selection makes it ({!Isa.select}): each
   runs the lines that [trip count] adds, with [count] the register buffer of
   the trips before it. *)
let repeated b bound trip =
  let count = start b 1 (imm b 0) in
  let loop = line b (Ops.loop (next b)) in
  let made = trip count in
  let counted = ins b (get b count) "ADD" [ imm b 1 ] in
  set b count counted;
  let again = line b (Toy.cmp (anew b counted) bound) in
  List.iter (fun u -> ignore (line b u)) (Toy.again loop [ again ]);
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
  | Divide_across (i, j, both) ->
      let by = divisor b (nth s.ints j) in
      let any = Isa.one_of (Toy.general b.machine) in
      let rest = Isa.vreg (-next b) Int32 b.other in
      let both = both && List.length b.other > 1 in
      let quotient = if both then Isa.vreg (-next b) Int32 b.other else any in
      let x = ins b ~regs:[ quotient; rest ] (nth s.ints i) "div" [ by ] in
      let across = Ops.after rest [ x ] :: s.across in
      let s = { s with across; ints = by :: s.ints } in
      if both then { s with across = x :: s.across }
      else { s with ints = x :: s.ints }
  | Take _ when s.across = [] -> s
  | Take i ->
      let reg = Isa.vreg (-next b) Int32 (Toy.general b.machine) in
      let x = line b (Isa.copy ~reg (anew b (nth s.across i))) in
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
      let trip count = nest b { s with ints = get b count :: s.ints } body in
      ignore (counted b bound trip);
      s
  | Repeat (trips, body) ->
      let trip _ = start b 1 (List.hd (nest b s body).ints) in
      { s with sums = repeated b (i32 trips) trip :: s.sums }

and write b name x =
  ignore (line b (Ops.ins ~dtype:Void (anew b b.output) name [ x ]))

and nest b s = List.fold_left (instr b) s

(* The list of [instrs], which may name a value 1, one of 1 in every lane, and
   an accumulator that starts from each. *)
let list_of ?(other = []) machine instrs =
  let b = { machine; output; other; lines = []; made = 0; buffers = [] } in
  ignore (line b output);
  let one = imm b 1 in
  let ones = ins b ~lanes one "STACK" [ one; one; one ] in
  let s =
    {
      ints = [ one ];
      vectors = [ ones ];
      sums = [];
      vector_sums = [];
      across = [];
    }
  in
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

(* Values, two divisions across files, and reads of what they made: of few
   registers, each then holds a value read before some result of theirs. The
   first read is no [Take], whose move [takes_stored] would count as a
   result's. *)
let crowded =
  let open Gen in
  let value = map (fun (a, b) -> Alu (Add, a, b)) (pair index index) in
  let across =
    map
      (fun (a, b, both) -> Divide_across (a, b, both))
      (triple index index bool)
  in
  let near = int_range 0 4 in
  let read =
    frequency
      [ (3, map (fun a -> Write a) near); (2, map (fun a -> Take a) near) ]
  in
  map
    (fun (values, divisions, reads) -> values @ divisions @ (Write 1 :: reads))
    (triple
       (list ~size:(int_range 2 4) value)
       (list ~size:(constant 2) across)
       (list ~size:(int_range 4 9) read))

(* Three of them, each on the trips of a loop or once. *)
let nests_across =
  let open Gen in
  let looped = map (fun (t, b) -> [ Loop (t, b) ]) (pair trips crowded) in
  let parts = list ~size:(constant 3) (one_of [ crowded; looped ]) in
  Gen.with_pp pp_nest (map List.concat parts)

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

(* The machine's instructions, whose registers lie in [banks]. *)
let isa ?(banks = 1) machine =
  let isa = Toy.isa machine in
  let in_banks (file : Isa.file) = { file with banks } in
  { isa with files = (fun threads -> List.map in_banks (isa.files threads)) }

(* Allocates the list, checked, and runs it before and after. *)
let allocated ?banks machine lines =
  let before, after =
    Allocation.allocate ~sets_flags:Toy.sets_flags (isa ?banks machine) lines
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

(* Each trip leaves two values that the next one reads in each other's
   register. *)
let changing_places =
  let shift b = Shift (Shl, 0, b) in
  let trip = [ shift 5; shift 0; shift 0; Write 4; Write 1; Write 0 ] in
  [ Loop (Value 0, [ Loop (Value 0, [ Loop (Constant 0, trip) ]) ]) ]

(* Whether two registers of [lines] change places right before a jump: one is
   copied into the other, and what this one held, last read from the frame, is
   read from there into the first. *)
let rec change_places ?(filled = []) = function
  | copy :: load :: jump :: _
    when List.map Isa.code [ copy; load; jump ]
         = [ Some "mov"; Some "fill"; Some "jne" ]
         && Option.equal ( == )
              (Isa.vdef (List.hd (Ops.src_without_body copy)))
              (Some (Isa.rdef load))
         && Option.equal ( == )
              (List.assq_opt (Isa.rdef copy) filled)
              (Some (List.hd (Ops.src_without_body load))) ->
      true
  | u :: rest ->
      let is_written (r, _) = List.memq r (Isa.regs u) in
      let filled = List.filter (Fun.negate is_written) filled in
      let filled =
        if Isa.is_label u then []
        else if Isa.code u = Some "fill" then
          (Isa.rdef u, List.hd (Ops.src_without_body u)) :: filled
        else filled
      in
      change_places ~filled rest
  | [] -> false

(* The registers that each jump of [lines] back to a loop's start comes after
   copies of: the slots that each copy is from and into, in order. Only the
   copies are seen that nothing else stands between and the jump. *)
let put_back lines =
  let slot r = (Ops.param_arg_of r).slot in
  let copy u =
    match (Isa.code u, Isa.regs u) with
    | Some "mov", [ d ] ->
        let source = Isa.vdef (List.hd (Ops.src_without_body u)) in
        Option.map (fun s -> (slot s, slot d)) source
    | _ -> None
  in
  let rec go copies = function
    | u :: rest when Isa.code u = Some "jne" -> List.rev copies :: go [] rest
    | u :: rest -> (
        match copy u with
        | Some moved -> go (moved :: copies) rest
        | None -> go [] rest)
    | [] -> []
  in
  go [] lines

(* A trip's first shift takes the register of a value read after it, which
   leaves for the one that the second gives up. *)
let moved_on =
  let shift a b = Shift (Shl, a, b) in
  let trip = [ shift 0 1; Divide (0, 0); Imm 0; Imm 0; shift 0 0; shift 6 0 ] in
  let none = Loop (Constant 0, []) and once = Repeat (0, []) in
  let inner =
    [ Divide_free (0, 0); none; Loop (Constant 0, trip); once; Write 0 ]
  in
  [ Loop (Constant 0, [ once; Loop (Constant 0, inner) ]) ]

(* An accumulator leaves its register in the inner loop. After it, the outer one
   sets the accumulator over a value that leaves too, where the trip's count is
   wanted a line later. *)
let set_over_one_that_left =
  let shift = Shift (Shl, 0, 0) in
  let inner =
    [ Divide_free (1, 0); Step (Add, 0, 0); Divide_free (0, 3); Write 3; shift ]
  in
  let set = [ Select (2, 1, 1, 0); Set (0, 0) ] in
  [ Loop (Constant 0, Loop (Constant 0, inner) :: Imm 0 :: shift :: set) ]

(* Whether a copy is into the register that one before it is from. *)
let rec is_chain = function
  | (from, _) :: rest ->
      List.exists (fun (_, d) -> d = from) rest || is_chain rest
  | [] -> false

let runs_the_same ?banks name machine =
  prop name ~count:400
    ~examples:
      [ subtracted_from; changing_places; moved_on; set_over_one_that_left ]
    nests (fun nest ->
      let after = allocated ?banks machine (list_of machine nest) in
      let has p = List.exists (exists p) nest in
      let is_filled = count "fill" after > 0 in
      cover ~share:0.1 "fills" (is_filled || machine == many);
      cover "a value put back where another was"
        (List.exists is_chain (put_back after)
        || machine == many || Option.is_some banks);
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

(* Whether a line that writes two registers of [lines] is followed by the store
   of one, then by a move of the other into it. *)
let rec takes_stored = function
  | u :: rest when List.compare_length_with (Isa.regs u) 1 > 0 ->
      let is_store u = List.mem (Isa.code u) [ Some "spill"; Some "mov" ] in
      let of_u = List.to_seq rest |> Seq.take_while is_store |> List.of_seq in
      let rec taken stored = function
        | u :: rest when Isa.code u = Some "spill" ->
            taken (Isa.rdef (List.hd (Ops.src_without_body u)) :: stored) rest
        | u :: rest -> List.memq (Isa.rdef u) stored || taken stored rest
        | [] -> false
      in
      taken [] of_u || takes_stored rest
  | _ :: rest -> takes_stored rest
  | [] -> false

(* The machine whose predicates overflow into integers. *)
let with_predicates ?(registers = 4) o =
  let machine = { few with general = registers } in
  let isa = Toy.isa machine in
  let integers = List.hd (isa.files 1) in
  (* A predicate's home is an integer, and that file holds the vectors too. *)
  let general = { integers with registers = Toy.general machine } in
  let predicates : Isa.file =
    { registers = Toy.predicates o; overflow = Into general; banks = 1 }
  in
  { isa with files = Fun.const [ predicates; integers ] }

let runs_the_same_across predicates =
  let is_across = function Divide_across _ -> true | _ -> false in
  let o = { Toy.predicates; scalars = 0; tokens = 0 } in
  prop
    (Printf.sprintf "a list computes the same beside %d predicates" predicates)
    ~count:400 nests_across (fun nest ->
      let before, after =
        Allocation.allocate ~sets_flags:Toy.sets_flags (with_predicates o)
          (list_of ~other:(Toy.predicates o) few nest)
      in
      equal (list store) (Toy.run before) (Toy.run after);
      cover ~share:0.03 "a result where its line's other was stored from"
        (takes_stored after);
      let in_loop = function
        | Loop (_, b) -> List.exists is_across b
        | _ -> false
      in
      cover "two files written in a loop" (List.exists in_loop nest))

(* Where a thread waits

   A fill stands as early as its register and its slot let it, in its block. *)

let waiting isa =
  let room _ ~workgroups:_ ~threads:_ held = held in
  let latency = Fun.const 1 and busy = Fun.const 0 and kept = Fun.const [] in
  { isa with Isa.pace = Some (Waits { latency; busy; kept; room }) }

let units_of r = List.init (Isa.units r) (Isa.part r)

(* Whether [u] reads or writes the physical unit [p]. *)
let names p u =
  let read = List.filter_map Isa.vdef (Ops.src_without_body u) in
  let of_call = if Ops.is Op.Call u then Isa.regs u @ read else [] in
  List.exists (fun r -> List.memq p (units_of r)) of_call

let is_loop u = Ops.is Op.Range u || Ops.is Op.If u

(* Whether ways part or meet at [u]. *)
let is_bound u = Isa.is_label u || is_loop u || List.exists is_loop (Ops.src u)
let is_fill u = Isa.code u = Some "fill"

(* What allocation puts between two lines, or leaves of one: a fill, a constant
   made again, a store, a copy between files. *)
let is_beside u =
  let is_made = function "imm" | "arg" -> true | _ -> false in
  let is_move = function "fill" | "spill" -> true | code -> is_made code in
  Option.fold (Isa.code u) ~none:(Ops.is Op.Noop u) ~some:is_move
  || Isa.is_copy u

(* Whether no line of the list lies between [fill] and what holds it below
   [above], the lines before it from the nearest on. *)
let rec is_early fill above =
  let slot = Ops.src_without_body fill in
  let spills u =
    Isa.code u = Some "spill"
    && List.equal ( == ) (List.tl (Ops.src_without_body u)) slot
  in
  match above with
  | u :: above ->
      names (Isa.rdef fill) u
      || spills u || is_bound u
      || (is_beside u && is_early fill above)
  | [] -> true

(* Each line of [lines] that [is_one], with those before it, from the nearest
   on, and those after it. *)
let around is_one lines =
  let rec go found above = function
    | u :: below ->
        let found = if is_one u then (u, above, below) :: found else found in
        go found (u :: above) below
    | [] -> found
  in
  go [] [] lines

(* A fill that each trip runs first, of a register that the trip then writes. *)
let starts_trip (fill, above, below) =
  let is_start =
    match List.drop_while is_beside above with
    | u :: _ ->
        Isa.is_label u && Ops.is Op.Range (List.hd (Ops.src_without_body u))
    | [] -> false
  in
  let p = Isa.rdef fill in
  let writes u =
    Ops.is Op.Call u && List.memq p (List.concat_map units_of (Isa.regs u))
  in
  is_start && List.exists writes (List.take_while (Fun.negate is_bound) below)

let precedes_gone (_, _, below) =
  match List.drop_while is_fill below with
  | u :: _ -> Ops.is Op.Noop u
  | [] -> false

(* A fill of a register that another line put before the same one fills too. *)
let fills_again (fill, above, _) =
  let beside = List.take_while is_beside above in
  List.exists (fun u -> Ops.is Op.Call u && names (Isa.rdef fill) u) beside

let fills_early name isa ?examples ~covers list_of nests =
  let isa = waiting isa in
  prop name ~count:400 ?examples nests (fun nest ->
      let before, after =
        Allocation.allocate ~sets_flags:Toy.sets_flags isa (list_of nest)
      in
      equal (list store) (Toy.run before) (Toy.run after);
      let after =
        Regalloc.allocate ~threads:1 isa (Isa.linear_ctx before) before
      in
      let fills = around is_fill after in
      let is_late (fill, above, _) = not (is_early fill above) in
      equal int ~msg:"fills that stand late" 0
        (List.length (List.filter is_late fills));
      let check (what, holds) = cover what (List.exists holds fills) in
      List.iter check covers)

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

let banks = Gen.int_range 1 4

(* The first slot past those of the general registers that [lines] names. *)
let general_named lines =
  let past n r =
    let slot = (Ops.param_arg_of r).slot in
    if slot < Toy.first_vector then Int.max n (slot + 1) else n
  in
  let named u = List.concat_map Isa.regs (u :: Ops.src_without_body u) in
  List.fold_left past 0 (List.concat_map named lines)

(* Of six values that were written, the third is read once more, beside a new
   value that finds the registers of the five others free. The first of these is
   in the third's bank. *)
let apart () =
  let values = List.init 6 (fun k -> Away (k, 0)) in
  let written = List.init 6 (fun k -> Write k) in
  let nest = values @ written @ [ Imm 2; Away (0, 4); Write 0 ] in
  let share_bank banks =
    let after = allocated ~banks many (list_of many nest) in
    let is_away u = Isa.code u = Some "away" in
    let last = List.nth (List.filter is_away after) 6 in
    let slot u = (Ops.param_arg_of (Option.get (Isa.vdef u))).slot in
    match List.map slot (Ops.src_without_body last) with
    | [ a; b ] -> a mod 2 = b mod 2
    | _ -> fail "it reads two registers"
  in
  equal bool ~msg:"without banks" true (share_bank 1);
  equal bool ~msg:"in two" false (share_bank 2)

let no_more =
  prop "a list names no more registers for its banks" ~count:400
    Gen.(pair banks free_nests)
    (fun (banks, nest) ->
      let before, after =
        Allocation.allocate ~sets_flags:Toy.sets_flags (isa ~banks many)
          (list_of many nest)
      in
      let used = pressure (Toy.isa many) before in
      assume (used.general <= many.general && used.vector <= many.vector);
      cover ~share:0.1 "banks and values enough" (banks > 1 && used.general > 4);
      at_most int ~than:used.general (general_named after))

let fits =
  prop "a list whose registers fit the files spills none" ~count:400
    Gen.(pair banks free_nests)
    (fun (banks, nest) ->
      let before, _ =
        Allocation.allocate ~sets_flags:Toy.sets_flags (Toy.isa many)
          (list_of many nest)
      in
      let machine = pressure (Toy.isa many) before in
      assume (machine.general <= 30 && machine.vector <= 32);
      cover ~share:0.1 "more values than a file of 4" (machine.general > 4);
      let after = allocated ~banks machine (list_of machine nest) in
      equal int ~msg:"spills" 0 (count "spill" after);
      equal int ~msg:"fills" 0 (count "fill" after))

(* Accumulators

   A tile: each trip adds to each of [sums] accumulators a product of one of two
   vectors and one broadcast value. [before] vectors take the first registers
   and leave them before the loop. *)
let tile ?(before = 0) machine ~step sums =
  let b = { machine; output; other = []; lines = []; made = 0; buffers = [] } in
  ignore (line b output);
  let zero = ins b ~lanes (imm b 0) "STACK" (List.init 3 (fun _ -> imm b 0)) in
  let early =
    List.init before (fun k ->
        ins b ~lanes (imm b k) "STACK" (List.init 3 (fun _ -> imm b k)))
  in
  let bufs = List.init sums (fun _ -> start b lanes zero) in
  List.iter (write b "st.4") early;
  counted b (i32 3) (fun count ->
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
let adds b sum v x = add b (add b (add b sum v x) v x) v x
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

let stays_in_place ?before ?(steps = 12) step vector =
  let machine = { Toy.general = 8; vector } in
  let after = allocated machine (tile ?before machine ~step 12) in
  let loop = in_loop after in
  equal int ~msg:"vector instructions in the loop" steps
    (count "ADD.4" loop + count "fma.4" loop);
  equal int ~msg:"moves in the loop" 0 (count "mov" loop);
  equal int ~msg:"spills" 0 (count "spill" after);
  equal int ~msg:"fills" 0 (count "fill" after)

let in_place name ?before ?steps step vector =
  test name (fun () -> stays_in_place ?before ?steps step vector)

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

(* Four values, which put a sum and the first of them in slots, then a step of
   the sum, whose line reads the sum for the last time and writes it anew. *)
let step_from_slot () =
  let values = List.init 4 (fun k -> Alu (Add, 0, k)) in
  let write = List.init 4 (fun k -> Write k) in
  let step = [ Get 0; Alu (Add, 1, 0); Set (0, 0); Get 0; Write 0 ] in
  allocated few (list_of few ([ Imm 5; Start 0 ] @ values @ write @ step))

let stored_where_read () =
  equal int ~msg:"stores of two values" 2 (count "spill" (step_from_slot ()))

let read_where_written () =
  let reads = List.filter reads_slot (step_from_slot ()) in
  equal int ~msg:"steps that read a slot" 1 (List.length reads)

(* A sum that adds the trip's number at each of two steps, and whose value
   before them is read between them. *)
let read_between_steps () =
  let trip = [ Get 0; Alu (Add, 0, 1); Write 1; Alu (Add, 0, 2); Set (0, 0) ] in
  let nest = [ Imm 5; Start 0; Loop (Constant 3, trip); Get 0; Write 0 ] in
  let after = allocated few (list_of few nest) in
  equal (list int) [ 5; 5; 7; 11 ] (last_stored 4 after)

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

let vector (m : Toy.machine) =
  List.init m.vector (fun k -> Isa.reg (Toy.first_vector + k))

(* The machine with its two kinds of registers in files of their own. Its sums
   can read either operand from a slot. *)
let in_two_files machine : Isa.t =
  let isa = Toy.isa machine in
  let file registers : Isa.file = { registers; overflow = Frame; banks = 1 } in
  let from_memory u k load =
    match Ops.src u with
    | [ body; a; b ] when k = 0 ->
        isa.from_memory (Ops.replace u ~src:[ body; b; a ]) 1 load
    | _ -> isa.from_memory u k load
  in
  let files _ = [ file (Toy.general machine); file (vector machine) ] in
  { isa with files; from_memory }

(* A sum of a value of each file, both in slots by then. *)
let read_from_one_slot () =
  let machine = { Toy.general = 3; vector = 2 } in
  let write x = Ops.ins ~dtype:Void output "st" [ x ] in
  let value choices k =
    let x = made ~choices (-1 - (2 * k)) (k + 1) in
    (x, Ops.ins ~regs:[ vreg ~choices (-2 - (2 * k)) ] x "NEG" [])
  in
  let values =
    List.init 3 (value (Toy.general machine))
    @ List.init 3 (fun k -> value (vector machine) (k + 3))
  in
  let results = List.map snd values in
  let a = List.nth results 0 and b = List.nth results 3 in
  let others = List.filter (fun x -> x != a && x != b) results in
  let sum = vreg ~choices:(Toy.general machine) (-20) in
  let sum = Ops.ins ~regs:[ sum ] a "ADD" [ b ] in
  let lines =
    (output :: List.concat_map (fun (x, y) -> [ x; y ]) values)
    @ List.map write others
    @ [ sum; write sum ]
  in
  let before, after =
    Allocation.allocate ~sets_flags:Toy.sets_flags (in_two_files machine) lines
  in
  equal int ~msg:"sums that read a slot" 1
    (List.length (List.filter reads_slot after));
  equal int ~msg:"the other is filled" 1 (count "fill" after);
  equal (list store) (Toy.run before) (Toy.run after)

(* A constant and a value beside more than the registers hold, the value read
   [later] lines after the constant. *)
let one_leaves later =
  let away slot a b = Ops.ins ~regs:[ vreg slot ] a "away" [ b ] in
  let c = made (-1) 7 in
  let v = away (-2) c c in
  let x = away (-3) v c in
  let y = away (-4) v v in
  let write x = Ops.ins ~dtype:Void output "st" [ x ] in
  let read = [ x; y; c ] @ List.init (later - 1) (fun _ -> y) @ [ v ] in
  let after = allocated few ([ output; c; v; x; y ] @ List.map write read) in
  count "spill" after

(* The constant costs a load, and the value a store too. So the value leaves
   where it is read more than twice as far ahead. *)
let price =
  cases "a constant leaves before a value read at most twice as far ahead"
    ~id:(fun (later, _) -> Printf.sprintf "%d lines later" later)
    [ (1, 0); (2, 0); (4, 1); (20, 1) ]
    (fun (later, spills) -> equal int ~msg:"spills" spills (one_leaves later))

(* The stores and fills of slots in the loop of [nest]. *)
let moved_in_trip nest =
  let loop = in_loop (allocated few (list_of few nest)) in
  (count "spill" loop, count "fill" loop)

(* A sum that each trip adds to after it read two constants. With the output and
   the trip's number they are more than the registers hold. *)
let running_sum () =
  let read = [ Alu (Add, 0, 1); Write 0; Alu (Add, 1, 3); Write 0 ] in
  let step = [ Get 0; Alu (Add, 0, 1); Set (0, 0) ] in
  let nest = [ Imm 3; Imm 4; Start 0; Loop (Constant 3, read @ step) ] in
  equal (pair int int) (0, 0) (moved_in_trip (nest @ [ Get 0; Write 0 ]))

(* The same sum, which four values send to a slot before the loop. *)
let running_sum_evicted () =
  let values = List.init 4 (fun k -> Alu (Add, 0, k)) in
  let write = List.init 4 (fun k -> Write k) in
  let read = [ Alu (Add, 0, 5); Write 0; Alu (Add, 1, 7); Write 0 ] in
  let step = [ Get 0; Alu (Add, 0, 1); Set (0, 0) ] in
  let nest =
    [ Imm 3; Imm 4; Start 0 ] @ values @ write
    @ [ Loop (Constant 3, read @ step); Get 0; Write 0 ]
  in
  let after = allocated few (list_of few nest) in
  greater int ~msg:"spills" ~than:0 (count "spill" after);
  equal (pair int int) (0, 0) (moved_in_trip nest)

(* A value that a loop reads and does not write is stored once, so that each
   trip only fills it. *)
let read_in_trip () =
  let trip =
    [ Alu (Add, 0, 0); Write 0; Alu (Add, 0, 3); Write 0; Alu (Add, 1, 3) ]
  in
  let nest =
    [ Imm 3; Alu (Add, 0, 0); Loop (Constant 3, trip @ [ Write 0 ]) ]
  in
  equal (pair int int) (0, 1) (moved_in_trip nest)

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

(* [b XOR a] or [a XOR b], where only [b] is read again: the result is over [a],
   whichever comes first. *)
let over_the_last_read is_first =
  let a = made (-1) 17 and b = made (-2) 5 in
  let x, y = if is_first then (a, b) else (b, a) in
  let d = Ops.ins ~regs:[ vreg (-3) ] x "XOR" [ y ] in
  let write x = Ops.ins ~dtype:Void output "st" [ x ] in
  let after = allocated few [ output; a; b; d; write d; write b ] in
  equal int ~msg:"moves" 0 (count "mov" after);
  equal (list int) [ 20; 5 ] (last_stored 2 after)

(* [a XOR b], where both are read again: one is copied, and both keep. *)
let over_neither () =
  let a = made (-1) 17 and b = made (-2) 5 in
  let d = Ops.ins ~regs:[ vreg (-3) ] a "XOR" [ b ] in
  let write x = Ops.ins ~dtype:Void output "st" [ x ] in
  let after = allocated few [ output; a; b; d; write d; write a; write b ] in
  equal int ~msg:"moves" 1 (count "mov" after);
  equal (list int) [ 20; 17; 5 ] (last_stored 3 after)

(* Each trip sets a sum to [x XOR sum], where [x] is read after the loop. *)
let over_a_sum_read_second () =
  let trip = [ Get 0; Alu (Xor, 2, 0); Set (0, 0) ] in
  let nest =
    [ Imm 5; Start 0; Imm 9; Loop (Constant 3, trip); Get 0; Write 0; Write 1 ]
  in
  let after = allocated few (list_of few nest) in
  equal int ~msg:"moves in the loop" 0 (count "mov" (in_loop after));
  equal (list int) [ 12; 9 ] (last_stored 2 after)

(* How many stores in slots [lines] has, and in how many slots. *)
let stores lines =
  let slot u = if Isa.code u = Some "spill" then Some (Ops.nth u 2) else None in
  let slots = List.filter_map slot lines in
  (List.length slots, List.length (List.sort_uniq Ops.compare slots))

(* [x], written twice, leaves its register, and [y] is written over it. Of [y]
   and [z] one then leaves for [v]: [y] is read four lines on, and [z], which
   never left, [later]. *)
let over_one_that_left later =
  let value slot a b = Ops.ins ~regs:[ vreg slot ] a "away" [ b ] in
  let write x = Ops.ins ~dtype:Void output "st" [ x ] in
  let c = made (-1) 7 in
  let first = value (-2) c c in
  let x = value (-2) c first and z = value (-4) c c in
  let y = Ops.ins ~regs:[ vreg (-3) ] x "XOR" [ c ] in
  let crowd = List.init 3 (fun k -> value (-10 - k) c c) in
  let v = value (-20) c c in
  let w = Ops.ins ~regs:[ vreg (-21) ] c "ADD" [ c ] in
  let read = [ v; w ] @ List.init (later - 4) (Fun.const y) @ [ z ] in
  stores
    (allocated few
       ([ output; c; first; write first; x ]
       @ crowd @ List.map write crowd @ [ z; y; v; w ] @ List.map write read))

(* A store of [y] was paid where [x] left, so [y] costs a fill, and [z] a store
   too. [y] leaves, for the slot of [x], where [z] is read less than twice as
   far ahead. *)
let price_over_one_that_left =
  cases "a value written over one that left leaves before one that never did"
    ~id:(fun (later, _) -> Printf.sprintf "%d lines later" later)
    [ (5, 1); (7, 1); (9, 2); (20, 2) ]
    (fun (later, slots) ->
      equal (pair int int) ~msg:"spills, slots" (2, slots)
        (over_one_that_left later))

(* [x], written twice, is read by [y] and then by a copy that nothing reads. The
   copy is gone, so [y] is a step of [x]: each leaves its register for the
   values of a [crowd], and both for one slot. *)
let read_by_a_copy_that_is_gone () =
  let value slot a b = Ops.ins ~regs:[ vreg slot ] a "away" [ b ] in
  let write x = Ops.ins ~dtype:Void output "st" [ x ] in
  let c = made (-1) 7 in
  let first = value (-2) c c in
  let x = value (-2) c first in
  let y = Ops.ins ~regs:[ vreg (-3) ] x "XOR" [ c ] in
  let crowd slot =
    let xs = List.init 3 (fun k -> value (slot - k) c c) in
    xs @ List.map write xs
  in
  let lines =
    [ output; c; first; write first; x ]
    @ crowd (-10)
    @ [ y; Isa.copy ~reg:(vreg (-4)) x ]
    @ crowd (-20)
    @ [ write y ]
  in
  equal (pair int int) ~msg:"spills, slots" (2, 1)
    (stores (allocated few lines))

(* [d] is set to [s], which nothing reads there, and then to [e], made before
   that. With the first copy gone, [s] is wanted no more where [e] is made. *)
let set_past_a_copy_that_is_gone () =
  let s = made (-1) 17 and e = made (-2) 5 in
  let d = vreg (-3) in
  let unread = Isa.copy ~reg:d s in
  let set = Isa.copy ~reg:d e in
  let use = Ops.ins ~dtype:Void output "st" [ set ] in
  let after = allocated few [ output; s; e; unread; set; use ] in
  equal int ~msg:"copies" 0 (count "mov" after);
  equal (list int) [ 5 ] (last_stored 1 after)

(* A value read after a line that must write the first register. *)
let read_past_a_fixed_write () =
  let first = [ List.hd (Toy.general few) ] in
  let x = made (-1) 17 and y = made (-2) 4 in
  let kept = Ops.ins ~regs:[ vreg (-3) ] x "ADD" [ y ] in
  let fixed = Ops.ins ~regs:[ vreg ~choices:first (-4) ] y "ADD" [ y ] in
  let write x = Ops.ins ~dtype:Void output "st" [ x ] in
  let after =
    allocated few [ output; x; y; kept; fixed; write fixed; write kept ]
  in
  equal int ~msg:"spills" 0 (count "spill" after);
  equal (list int) [ 8; 21 ] (last_stored 2 after)

(* A value read past a write of the first register, where the second holds a
   dead value that is written again before that write: it takes the second. *)
let read_past_a_later_claim () =
  let machine = { few with general = 5 } in
  let at k = [ List.nth (Toy.general machine) k ] in
  let out = Isa.vreg (-6) Uint64 (at 4) in
  let output = Ops.ins ~regs:[ out ] (i32 0) "arg" [] in
  let y = made ~choices:(at 2) (-1) 4 and z = made ~choices:(at 3) (-2) 1 in
  let twice = vreg ~choices:(at 1 @ at 0) (-3) in
  let dead = Ops.ins ~regs:[ twice ] (i32 9) "imm" [] in
  let kept = Ops.ins ~regs:[ vreg (-4) ] y "ADD" [ z ] in
  let again = Ops.ins ~regs:[ twice ] y "ADD" [ y ] in
  let fixed = Ops.ins ~regs:[ vreg ~choices:(at 0) (-5) ] z "ADD" [ z ] in
  let write x = Ops.ins ~dtype:Void output "st" [ x ] in
  let after =
    allocated machine
      ([ output; y; z; dead; write dead; kept; again; write again ]
      @ [ fixed; write fixed; write kept ])
  in
  equal int ~msg:"spills" 0 (count "spill" after);
  equal (list int) [ 8; 2; 5 ] (last_stored 3 after)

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

(* A loop reads the first unit of a pair, then a value from the frame, two in
   registers, and long after them the pair's second unit. The pair is kept
   whole, so the value from the frame takes the place of [n], though the second
   unit is read later. *)
let kept_whole () =
  let machine = { few with general = 8 } in
  let four = List.take 4 (List.drop 2 (Toy.general machine)) in
  let b = { machine; output; other = []; lines = []; made = 0; buffers = [] } in
  let x = Isa.reg 7 in
  let value choices n =
    let reg = Isa.vreg (-next b) Int32 choices in
    line b (Ops.ins ~regs:[ reg ] x "ADD" [ i32 n ])
  in
  ignore (line b output);
  ignore (line b x);
  let reg = Isa.vreg (-next b) Int32 (Toy.aligned 2 four) in
  let pair = line b (Toy.ins ~lanes:2 ~regs:[ reg ] x "STACK" [ x ]) in
  let n = value four 1 and u = value four 2 in
  let t = value (List.drop 3 four) 3 in
  let trip count =
    List.iter (write b "st") [ Isa.part pair 0; u; t; n ];
    List.iter (write b "st") (List.init 20 (Fun.const count));
    write b "st" (Isa.part pair 1)
  in
  counted b (i32 2) trip;
  let before, after =
    Allocation.allocate ~sets_flags:Toy.sets_flags (Toy.isa machine)
      (List.rev b.lines)
  in
  equal (list store) (Toy.run before) (Toy.run after);
  let is_second u =
    Isa.code u = Some "spill"
    && Option.equal ( == )
         (Isa.vdef (List.hd (Ops.src_without_body u)))
         (Some (Isa.reg 3))
  in
  equal int ~msg:"stores of the second unit" 0
    (List.length (List.filter is_second after))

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
  let lines = [ output; x; t; i; moved; again i; store_of moved ] in
  raises_match
    (Exn.invalid_arg
       ~sub:
         "line 5 of a list ends a loop or a branch whose ways leave a register")
    (fun () ->
      Regalloc.allocate ~threads:1 (Toy.with_others o few)
        (Isa.linear_ctx lines) lines)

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
    @ [ i; late; again i; store_of late; store_of kept ]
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

(* Five predicates that each trip of a loop reads before five of its own take
   their registers, so that its end puts them back, by way of a file of three
   registers. *)
let put_back_in_turn () =
  let o = { Toy.predicates = 5; scalars = 0; tokens = 0 } in
  let m = { few with general = 3 } in
  let ks = List.init 5 Fun.id in
  let made_of x slot k =
    let p = vreg ~choices:(Toy.predicates o) (slot - k) in
    Ops.ins ~regs:[ p ] x "ADD" [ i32 k ]
  in
  let x = made ~choices:(general 3) (-1) 10 in
  let kept = List.map (made_of x (-10)) ks in
  let trip count =
    let own = List.map (made_of count (-20)) ks in
    List.map store_of kept @ own @ List.map store_of own
  in
  let lines = (x :: kept) @ Toy.counted m ~id:(-4) 3 trip in
  equal (list int)
    (List.concat_map
       (fun trip -> List.map (( + ) 10) ks @ List.map (( + ) trip) ks)
       [ 0; 1; 2 ])
    (all_stored ~isa:(with_predicates ~registers:3 o) lines)

(* Of two places, a value [a] from before the loop has one. A trip reads it,
   writes two more while it is to be read again, and has it back in the place
   that the first of them gives up, beside the second. *)
let moved_by_trip (isa, choices) =
  let x = made ~choices:[ Isa.reg 0 ] (-1) 10 in
  let units = Isa.units (List.hd choices) in
  let value of_ slot k =
    let r = Isa.vreg slot Int32 choices in
    let line =
      if units = 1 then Ops.ins ~regs:[ r ] of_ "ADD" [ i32 k ]
      else Isa.join Int32 ~reg:r (List.init units (Fun.const of_))
    in
    (line, store_of line)
  in
  let a, store_a = value x (-2) 1 in
  let trip count =
    let b, store_b = value count (-3) 20 and c, store_c = value count (-4) 30 in
    [ store_a; b; c; store_b; store_a; store_c ]
  in
  let lines =
    (output :: x :: a :: Toy.counted { few with general = 4 } ~id:(-5) 2 trip)
    @ [ store_a ]
  in
  let before, after =
    Allocation.allocate ~sets_flags:Toy.sets_flags isa lines
  in
  equal (list store) (Toy.run before) (Toy.run after);
  let is_between (s, d) =
    let is_unit p r =
      let first = (Ops.param_arg_of r).slot in
      first <= p && p < first + Isa.units r
    in
    List.for_all (fun p -> List.exists (is_unit p) choices) [ s; d ]
  in
  equal (list int) [ units ]
    (List.map
       (fun l -> List.length (List.filter is_between l))
       (put_back after))

let two_places =
  let o = { Toy.predicates = 2; scalars = 0; tokens = 0 } in
  let with_general n = Toy.isa { few with general = n } in
  [
    ("a register", (with_general 4, [ Isa.reg 2; Isa.reg 3 ]));
    ("a run", (with_general 8, [ Isa.reg ~units:2 4; Isa.reg ~units:2 6 ]));
    ("a predicate", (with_predicates o, Toy.predicates o));
  ]

let places_changed () =
  let after = allocated few (list_of few changing_places) in
  equal bool ~msg:"two registers change places" true (change_places after)

let units_of_runs =
  group "runs"
    [
      test "a physical run written by an instruction is read by unit"
        physical_run;
      test "two results in one run go together" two_of_a_run;
      test "a physical run on a line of its own is read by unit" own_run;
      test "a loop starts with a run whole" kept_whole;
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
      test "what a branch's jump reads is filled before the branch"
        filled_for_jump;
      test "a loop puts back more registers than the file they go through has"
        put_back_in_turn;
      test "of two values that changed places one is read back" places_changed;
      cases "a value that a trip moved is copied back" ~id:fst two_places
        (fun (_, places) -> moved_by_trip places);
    ]

(* Lists of runs

   Singles, some of two registers alone, joined into runs of 1 to 4, written
   over their first operand, read whole and by unit, written in place by unit,
   physical runs in an instruction's registers and on a line of their own; in
   loops, whose test may read a unit of a run, and in branches, whose jump may
   read a register, both of which write runs that are read after them. On a
   machine of other files, predicates that overflow through scalars into
   integers, and copies of the list's own from file to file. An instruction
   names what it reads as [instr] does. *)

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

and joined b files xs =
  let width = List.length xs in
  let register = Isa.vreg (-next b) Int32 (runs_of files.units width) in
  let value = line b (Isa.join Int32 ~reg:register (List.map (anew b) xs)) in
  { value; register; width; fixed = None }

and looped b files ~own s bound body =
  let trip _ =
    let singles = readable s s.singles in
    ignore (List.fold_left (run_instr b files ~own) { s with singles } body)
  in
  counted b bound trip;
  s

(* The list of [instrs], after a physical run of [own] units on its own line,
   and stores of the last runs it made outside loops and branches. *)
let runs_list machine files (own, instrs) =
  let b = { machine; output; other = []; lines = []; made = 0; buffers = [] } in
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

let rec run_body depth =
  let within gen make =
    Gen.map (fun (x, b) -> make x b) (Gen.pair gen (run_body (depth - 1)))
  in
  let loops () =
    [
      (3, within (Gen.int_range 0 2) (fun n b -> Run_loop (n, b)));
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

(* A run computed over one that left its register is one with it, so to put a
   unit of it out again costs a fill alone. It leaves for a value of one unit,
   where another unit is wanted later and costs a store too. *)
let over_a_run_that_left =
  ( 0,
    [ Into (0, 0, 0); Store_run 0; Store_run 0; Single (0, true) ]
    @ [ Join [ 0; 0; 0; 0 ]; Sub_runs (0, 0); Run_loop (0, []); Unit (0, 0) ]
    @ [ Sub_runs (8, 0); Predicate 0 ] )

(* The same, where the run left in a loop inside others. *)
let over_a_run_that_left_in_a_loop =
  let none = Run_loop (0, []) and single = Single (0, false) in
  let first = [ Into (0, 0, 0); Store_run 0; single; Join [ 0 ]; single ] in
  let second =
    [ Single (0, true); single; single; single; Join [ 0 ] ]
    @ [ single; single; single; single ]
  in
  let body =
    [ Store_run 0; Store_run 0; none; none; Run_loop (0, first) ]
    @ [ none; none; Run_loop (0, second) ]
  in
  ( 0,
    [ none; Predicate 0; Run_loop (0, body); Sub_runs (0, 0); Sub_runs (1, 0) ]
    @ [ Join [ 0; 0; 0 ]; Predicate 0 ] )

let runs_compute_the_same name machine ?(isa = Toy.isa machine) files =
  prop name ~count:300
    ~examples:
      [ written_beside; over_a_run_that_left; over_a_run_that_left_in_a_loop ]
    run_nests (fun (own, nest) ->
      let lines = runs_list machine files (own, nest) in
      let before, after =
        Allocation.allocate ~sets_flags:Toy.sets_flags isa lines
      in
      equal (list store) (Toy.run before) (Toy.run after);
      let has p = List.exists (mentions p) nest in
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

(* The most units of each file live at one of [ready]. A copy from several
   registers is ready as a line for each, and between those what it has written
   and what it will read are live beside each other. *)
let most_live isa ready =
  let into u =
    let whole r = match Isa.part_of r with Some (r, _, _) -> r | None -> r in
    match Isa.defined isa u with
    | [ { name; _ } ] when Isa.is_copy u -> Some (whole name)
    | _ -> None
  in
  let starts = function
    | u :: before :: _ -> (
        match (into u, into before) with
        | Some r, Some r' -> r != r'
        | _ -> true)
    | _ -> true
  in
  let rec first before = function
    | [] -> []
    | u :: us -> starts (u :: before) :: first (u :: before) us
  in
  let add most n starts = if starts then Int.max most n else most in
  let most live = List.fold_left2 add 0 live (first [] ready) in
  List.map most (Regalloc.live ~threads:1 isa ready)

(* Both ask [Lives], but each reads the list itself, the allocator once it is
   ready. *)
let counts_the_same =
  let machine = { few with general = 12 } in
  let o = { Toy.predicates = 2; scalars = 2; tokens = 0 } in
  let isa = Toy.with_others o machine in
  let files = { units = 12; others = [ Toy.predicates o; Toy.scalars o ] } in
  prop "the linearizer counts the registers that are live" ~count:300
    ~examples:[ written_beside ] run_nests (fun (own, nest) ->
      let lines = runs_list machine files (own, nest) in
      let ready, _ = Allocation.allocate ~sets_flags:Toy.sets_flags isa lines in
      let writes = List.exists (function Into _ -> true | _ -> false) in
      cover "a write that a branch may skip"
        (List.exists
           (mentions (function
             | Branch (_, _, body) -> writes body
             | _ -> false))
           nest);
      cover "a write in a loop"
        (List.exists
           (mentions (function
             | Run_loop (_, body) | While (_, _, body) -> writes body
             | _ -> false))
           nest);
      equal (list int) (most_live isa ready)
        (Linearizer.most_held ~threads:1 isa lines))

let runs_law =
  let o = { Toy.predicates = 2; scalars = 2; tokens = 0 } in
  let narrow = { Toy.predicates = 3; scalars = 1; tokens = 0 } in
  let few = { few with general = 12 } and more = { few with general = 20 } in
  group "lists of runs"
    [
      counts_the_same;
      runs_compute_the_same "a list of runs computes the same in few registers"
        few
        { units = 12; others = [] };
      runs_compute_the_same "a list of runs computes the same in more registers"
        more
        { units = 20; others = [] };
      runs_compute_the_same "a list of runs through files computes the same" few
        ~isa:(Toy.with_others o few)
        { units = 12; others = [ Toy.predicates o; Toy.scalars o ] };
      runs_compute_the_same
        "a list of runs through a smaller file computes the same" few
        ~isa:(Toy.with_others narrow few)
        { units = 12; others = [ Toy.predicates narrow ] };
    ]

(* The inner loop's trips take the register that a unit read in each had before
   it: that unit is filled as each starts. *)
let filled_every_trip =
  let inner =
    [ Single (2, false); Single (0, false); Store_own 2; Sub_runs (0, 0) ]
  in
  let outer = [ Into (0, 0, 0); While (6, 0, inner) ] in
  (1, [ Store_run 0; Single (0, false); Predicate 0; While (0, 0, outer) ])

(* Before the last loop, a value moves out of a register and another is filled
   into it, by a fill that stands earlier. *)
let filled_where_one_left =
  let trip =
    let compute = [ Join [ 6; 6; 0; 0 ]; Join [ 0 ] ] in
    (Store_run 0 :: compute)
    @ [ Store_run 0; While (11, 1, [ Join [ 0 ] ]) ]
    @ [ Single (1, false); Into (0, 2, 0) ]
  in
  let single = Single (0, false) in
  let stored = [ Run_loop (0, []); Store_run 0; Store_own 0 ] in
  let before =
    (Predicate 0 :: single :: single :: stored) @ [ Copy_across (0, 0); single ]
  in
  (0, before @ [ Run_loop (1, trip) ])

(* Before a loop, a constant is made in a register while every other is held,
   and a run then leaves some of those, by fills that stand earlier. *)
let left_after_a_fill =
  let inner =
    [ Join [ 0 ]; Store_run 0; Sub_runs (8, 0); Store_run 0; Store 4 ]
  in
  let trip = [ Join [ 0; 0; 0; 0 ]; While (0, 0, inner) ] in
  let before =
    [ Single (0, false); Join [ 0; 0; 0 ]; Fixed (1, [ 0; 0; 0; 0 ]) ]
  in
  (0, before @ [ Single (2, true); Run_loop (0, trip) ])

(* A run is computed over one that left its register, and a unit of it leaves
   again for a fill that stands earlier. *)
let left_again_for_a_fill =
  let none = Run_loop (0, []) in
  let trip =
    (Fixed (0, [ 0; 0; 0 ]) :: Into (0, 1, 0) :: List.init 6 (Fun.const none))
    @ [ Store_run 0 ]
  in
  ( 0,
    [ Run_loop (0, trip); Sub_runs (0, 0); none; Sub_runs (1, 0) ]
    @ [ Predicate 0; Store_own 0; Join [ 11 ] ] )

let fills_early_law =
  let o = { Toy.predicates = 1; scalars = 0; tokens = 0 } in
  let twelve = { few with general = 12 } in
  group "where a thread waits"
    [
      fills_early "a fill stands where its register is free" (Toy.isa few)
        ~covers:[ ("a fill before a line that is gone", precedes_gone) ]
        (list_of few) nests;
      fills_early "a fill stands so beside a file that overflows into registers"
        (with_predicates o)
        ~covers:[ ("two fills of a register before a line", fills_again) ]
        (list_of ~other:(Toy.predicates o) few)
        nests_across;
      fills_early "a fill of a unit of a run stands so" (Toy.isa twelve)
        ~examples:
          [
            filled_every_trip;
            filled_where_one_left;
            left_after_a_fill;
            left_again_for_a_fill;
          ]
        ~covers:[ ("a fill that starts a trip", starts_trip) ]
        (runs_list twelve { units = 12; others = [] })
        run_nests;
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
      (let start = Ops.v Op.If ~src:[ Ops.v Op.Noop ] and x = made (-1) 1 in
       let read = Ops.ins ~regs:[ vreg (-2) ] x "NEG" [] in
       refused "a register that a branch alone writes" ~sub:"line 1"
         [ start; x; Ops.v Op.Endif ~src:[ start ]; read ]);
      (let x n = made ~choices:[ Isa.reg 1 ] n n in
       refused "two operands that take one register alone" ~sub:"line 2"
         [
           x (-1); x (-2); Ops.ins ~regs:[ vreg (-3) ] (x (-1)) "MAX" [ x (-2) ];
         ]);
      refused "a range no line ends" ~sub:"line 0" [ Ops.range (Int 2) [ 0 ] ];
      (let r = Ops.range (Int 2) [ 0 ] and x = made (-1) 1 in
       refused "a loop that ends on a line that reads a register" ~sub:"line 2"
         [ x; r; Ops.ins ~dtype:Void r "jne" [ x ] ]);
      (let r = Ops.range (Int 2) [ 0 ] in
       refused "a line that reads a loop's range before its end" ~sub:"line 1"
         [ r; Ops.ins ~dtype:Void r "jz" []; again r ]);
      (let a = Ops.range (Int 2) [ 0 ] and b = Ops.range (Int 2) [ 1 ] in
       let ends_b = Ops.ins ~dtype:Void b "jne" [ a ] in
       refused "a line that ends a loop and reads the one around it"
         ~sub:"line 2 of a list reads a loop that a later line ends"
         [ a; b; ends_b; again a ]);
      (let a = Ops.range (Int 2) [ 0 ] and b = Ops.range (Int 2) [ 1 ] in
       refused "loops that cross"
         ~sub:"line 2 of a list ends a loop that is not"
         [ a; b; again a; again b ]);
      (let a = Ops.range (Int 2) [ 0 ] and b = Ops.range (Int 2) [ 1 ] in
       refused "a line that ends two loops"
         ~sub:"line 2 of a list ends a loop that is not"
         [ a; b; Ops.ins ~dtype:Void a "jne" [ b ] ]);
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
      runs_the_same_across 1;
      runs_the_same_across 2;
      runs_the_same ~banks:2
        "a list computes the same in registers of two banks"
        { Toy.general = 6; vector = 4 };
      cases "a register evicted before a loop that stores it, read after"
        ~id:(fun (trips, _) -> Printf.sprintf "%d trips" trips)
        [ (0, 5); (1, 7); (2, 7) ]
        (fun (trips, expected) -> read_after_loop trips expected);
      test "a constant is made again where it left its register" remade;
      price;
      price_over_one_that_left;
      test "a loop's constants leave before its running value" running_sum;
      test "they do where the value left its register before the loop"
        running_sum_evicted;
      test "a value that a loop only reads leaves before one it writes"
        read_in_trip;
      test "a result of one choice leaves another elsewhere" one_result_fixed;
      test "a result of one choice moves another out of its register"
        fixed_result_moves_one;
      test "a register written over a first operand and read as another"
        over_its_second;
      test "a value read past a write of a fixed register takes another"
        read_past_a_fixed_write;
      test "it takes that of a dead value before it" read_past_a_later_claim;
      cases "of two operands that commute, the one read last is written over"
        ~id:(fun is_first -> if is_first then "the first" else "the second")
        [ true; false ] over_the_last_read;
      test "of two operands read again, one is copied" over_neither;
      test "a sum read second stays in its register" over_a_sum_read_second;
      test "a step keeps its sum's slot past a copy that is gone"
        read_by_a_copy_that_is_gone;
      test "a copy goes past one that is gone" set_past_a_copy_that_is_gone;
      finds_registers;
    ]

let registers =
  group "registers"
    [
      test "a line reads one operand from a slot, whatever its files"
        read_from_one_slot;
      fits;
      no_more;
      test "two values read together lie in two banks" apart;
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
      in_place "a sum of three such steps stays in its own" ~before:2 ~steps:36
        adds 16;
      test "a sum's value read after its next step stays apart from it"
        read_between_steps;
      test "a value is stored only where its slot is then read"
        stored_where_read;
      test "a value is read from its slot by the line that writes it anew"
        read_where_written;
      test "a loop fills nothing that its trips evict unread" filled_once;
      test "a register that every trip writes first is free before the loop"
        written_every_trip;
    ]

let () =
  exit
    (run "Tolk.Regalloc"
       [ values; registers; fills_early_law; units_of_runs; runs_law; refusals ])
