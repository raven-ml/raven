(* Tests of Tolk.Branches: what kernels with gated stores write, run in a toy
   instruction set, and what their branches are around. *)

open Windtrap
open Tolk
module O = Ops.O

let rows = 5
let width = 4
let cells = rows * width
let i32 n = Ops.int ~dtype:Int32 n
let zero = i32 0
let range n axis = Ops.range ~dtype:Int32 (Int n) [ axis ]
let buffer slot n = Shape.param ~shape:[ Int n ] slot Dtype.Int32
let at b i = Ops.index b [ i ]
let read b i = Ops.load (at b i) []
let write b i v = Ops.store (at b i) v
let i = range rows 0
let j = range width 1
let cell = O.((i * i32 width) + j)
let a = buffer 1 rows
let b = buffer 2 cells
let out = buffer 3 cells
let other = buffer 4 cells

let kernel effects =
  Ops.sink ~kernel:(Ops.kernel_info ~name:"test" ~opts_to_apply:[] ()) effects

let over r effects = Ops.end_ (Ops.group effects) [ r ]
let if_ gate i = Shape.valid i gate

(* Of a row, of a cell, and of the number of a row. *)
let in_row = O.(read a i < i32 1)
let in_cell = O.(read b cell < i32 2)
let of_count = O.(i32 1 < i)

(* Work enough for a branch, whatever its gate: [x] and 80 operations on [y]. *)
let steps = List.init 40 succ
let busy x y = List.fold_left (fun x k -> O.(x lxor (y + i32 k))) x steps
let busied x y = List.fold_left (fun x k -> x lxor (y + k)) x steps

(* A register, or memory of the kernel, of [n] elements. *)
let scratch ?(addrspace = Dtype.Reg) n =
  Shape.placeholder ~slot:9 ~addrspace [ n ] Dtype.Int32

(* Kernels, each with what it writes by its definition: from [a] and [b], into
   [out] and [other]. *)

type run = { a : int array; b : int array; out : int array; other : int array }

let each n f = List.iter f (List.init n Fun.id)

let each_cell f =
  each rows (fun i -> each width (fun j -> f i ((i * width) + j)))

let copies gate =
  let place = if_ gate cell in
  [ write out place (busy (read b place) (read b place)) ]

let copied r k = r.out.(k) <- busied r.b.(k) r.b.(k)

let adds gate =
  let place = if_ gate cell in
  [
    write out place O.(read out place + busy zero (read b place));
    write other place (i32 1);
  ]

let added r k =
  r.out.(k) <- r.out.(k) + busied 0 r.b.(k);
  r.other.(k) <- 1

let rowwise effects = kernel [ over i [ over j effects ] ]

let gated =
  [
    ( "rows",
      rowwise (copies in_row),
      fun r -> each_cell (fun i k -> if r.a.(i) < 1 then copied r k) );
    ( "cells",
      rowwise (copies in_cell),
      fun r -> each_cell (fun _ k -> if r.b.(k) < 2 then copied r k) );
    ( "cells of some rows, added to",
      rowwise (adds Ops.(O.( land ) in_row in_cell)),
      fun r ->
        each_cell (fun i k -> if r.a.(i) < 1 && r.b.(k) < 2 then added r k) );
    ( "rows, and cells of each",
      rowwise (copies in_row @ List.tl (adds in_cell)),
      fun r ->
        each_cell (fun i k ->
            if r.a.(i) < 1 then copied r k;
            if r.b.(k) < 2 then r.other.(k) <- 1) );
    ( "elements a column places, some past the end",
      (let p = O.(read a i * i32 7) in
       let place = if_ O.(p < i32 cells) p in
       kernel [ over i [ write out place O.(read out place + i) ] ]),
      fun r ->
        each rows (fun i ->
            let p = r.a.(i) * 7 in
            if p < cells then r.out.(p) <- r.out.(p) + i) );
    ( "the greatest that a column places, and where one landed",
      (let p = O.(read a i * i32 7) in
       let inside = O.(p < i32 cells) in
       let is_greater = O.(read out (if_ inside p) < i) in
       kernel
         [
           over i
             [
               write out (if_ Ops.(O.( land ) inside is_greater) p) i;
               write other (if_ inside p) (i32 1);
             ];
         ]),
      fun r ->
        each rows (fun i ->
            let p = r.a.(i) * 7 in
            if p < cells then begin
              r.out.(p) <- Int.max r.out.(p) i;
              r.other.(p) <- 1
            end) );
    ( "what another store left",
      (let first = write out (if_ in_row i) (busy (read b i) i) in
       let left = read (Ops.after out [ first ]) zero in
       kernel
         [ over i [ first; write other (if_ in_row i) (busy left (read b i)) ] ]),
      fun r ->
        each rows (fun i ->
            if r.a.(i) < 1 then begin
              r.out.(i) <- busied r.b.(i) i;
              r.other.(i) <- busied r.out.(0) r.b.(i)
            end) );
    ( "the greatest that a column places",
      (let p = O.(read a i * i32 7) in
       let inside = O.(p < i32 cells) in
       let is_greater = O.(read out (if_ inside p) < i) in
       let place = if_ Ops.(O.( land ) inside is_greater) p in
       kernel [ over i [ write out place i ] ]),
      fun r ->
        each rows (fun i ->
            let p = r.a.(i) * 7 in
            if p < cells then r.out.(p) <- Int.max r.out.(p) i) );
  ]

(* [on] where a row's element is below 1, and [off] elsewhere. *)
let chosen on off = Ops.where in_row on off

(* [x] by a row's [a], or a cell's work in the rows where that is 0. *)
let divided op =
  let by = read a i in
  Ops.where (Ops.eq by zero)
    (busy (read b cell) j)
    (Ops.alu (read b i) op [ by ])

let divided_as op r i k =
  let by = r.a.(i) in
  if by = 0 then busied r.b.(k) (k mod width) else op r.b.(i) by

(* What a row reads far past the end in the rows left out, where a gate of the
   row lets it in the others and one of the cell, which never holds, there. *)
let let_in =
  let gate = chosen O.(read b i < i32 2) O.(read b cell < i32 (-1)) in
  read b (if_ gate O.((read a i * i32 cells) + i))

(* [x] and the first 6 operations of [busy x y], and what they give. *)
let short = List.init 3 succ
let some x y = List.fold_left (fun x k -> O.(x lxor (y + i32 k))) x short
let somed x y = List.fold_left (fun x k -> x lxor (y + k)) x short

(* [on] where a row's element and a cell's are both low, and [off] elsewhere. *)
let chosen_twice on off = Ops.where Ops.(O.( land ) in_row in_cell) on off

(* The sum of 8 elements of [b], each loaded under the gate of its row, and its
   number elsewhere, and that sum. *)
let gated_sum =
  let load k =
    let past = k * width in
    let place = O.((cell + i32 past) % i32 cells) in
    chosen (read b (if_ in_row place)) (i32 k)
  in
  List.fold_left O.( + ) (load 0) (List.init 7 (fun k -> load (k + 1)))

let gated_summed r i k =
  let term n = if r.a.(i) < 1 then r.b.((k + (n * width)) mod cells) else n in
  List.fold_left ( + ) 0 (List.init 8 term)

(* The sum of 5 elements of [b], each read where its row's gate holds, and past
   the end of [b] where it does not, and that sum. *)
let far_sum =
  let load k =
    let place = O.((read a i * i32 cells) + ((cell + i32 k) % i32 cells)) in
    read b (if_ in_row place)
  in
  List.fold_left O.( + ) (load 0) (List.init 4 (fun k -> load (k + 1)))

let far_summed r i k =
  if r.a.(i) < 1 then
    List.fold_left ( + ) 0 (List.init 5 (fun n -> r.b.((k + n) mod cells)))
  else 0

(* Two stores whose selections each leave out little. *)
let little =
  [
    write out cell (chosen (some (read b cell) j) i);
    write other cell (chosen (some i (read b cell)) j);
  ]

let selections =
  [
    ( "one of two values of a row",
      rowwise [ write out cell (chosen (busy (read b cell) j) (i32 7)) ],
      fun r ->
        each_cell (fun i k ->
            let j = k mod width in
            r.out.(k) <- (if r.a.(i) < 1 then busied r.b.(k) j else 7)) );
    ( "a selection in what another selects",
      (let x = read b cell in
       let inner = O.(chosen x (busy x i) + i32 1) in
       rowwise [ write out cell (chosen (busy inner j) inner) ]),
      fun r ->
        each_cell (fun i k ->
            let x = r.b.(k) in
            r.out.(k) <-
              (if r.a.(i) < 1 then busied (x + 1) (k mod width)
               else busied x i + 1)) );
    ( "what is computed of one of two values of a row",
      rowwise
        [ write out cell O.(j - (chosen (busy (read b cell) j) (i32 7) * j)) ],
      fun r ->
        each_cell (fun i k ->
            let j = k mod width in
            let x = if r.a.(i) < 1 then busied r.b.(k) j else 7 in
            r.out.(k) <- j - (x * j)) );
    ( "two values of a row, where a cell is gated",
      rowwise [ write out (if_ in_cell cell) (chosen (busy (read b cell) j) i) ],
      fun r ->
        each_cell (fun i k ->
            if r.b.(k) < 2 then
              r.out.(k) <-
                (if r.a.(i) < 1 then busied r.b.(k) (k mod width) else i)) );
    ( "one of two values of a row, which gives the trips too",
      (let j =
         Ops.range ~dtype:Int32 (Sym (chosen (i32 width) (i32 1))) [ 1 ]
       in
       let cell = O.((i * i32 width) + j) in
       let x = chosen (busy (read b cell) j) (i32 7) in
       kernel [ over i [ over j [ write out cell x ] ] ]),
      fun r ->
        each_cell (fun i k ->
            let j = k mod width in
            if r.a.(i) < 1 then r.out.(k) <- busied r.b.(k) j
            else if j < 1 then r.out.(k) <- 7) );
    ( "what it is stored over",
      rowwise [ write out cell (chosen (busy (read out cell) j) zero) ],
      fun r ->
        each_cell (fun i k ->
            r.out.(k) <-
              (if r.a.(i) < 1 then busied r.out.(k) (k mod width) else 0)) );
    ( "a quotient by what is 0 in the other rows",
      rowwise [ write out cell (divided Truncdiv) ],
      fun r -> each_cell (fun i k -> r.out.(k) <- divided_as ( / ) r i k) );
    ( "a remainder by what is 0 in the other rows",
      rowwise [ write out cell (divided Truncmod) ],
      fun r -> each_cell (fun i k -> r.out.(k) <- divided_as ( mod ) r i k) );
    ( "what a row reads at a place past the end in the others",
      (let place = O.((read a i * i32 cells) + i) in
       let x = read b (chosen place j) in
       rowwise [ write out cell (chosen (busy x j) (i32 5)) ]),
      fun r ->
        each_cell (fun i k ->
            r.out.(k) <-
              (if r.a.(i) < 1 then busied r.b.(i) (k mod width) else 5)) );
    ( "what a row's gate lets it read, and a cell's gate in the others",
      rowwise [ write out cell (chosen (busy let_in j) (i32 5)) ],
      fun r ->
        each_cell (fun i k ->
            let x = if r.b.(i) < 2 then r.b.(i) else 0 in
            r.out.(k) <- (if r.a.(i) < 1 then busied x (k mod width) else 5)) );
    ( "one of two values of a row and a cell",
      rowwise [ write out cell (chosen_twice (busy (read b cell) j) i) ],
      fun r ->
        each_cell (fun i k ->
            let x = r.b.(k) in
            let is_low = r.a.(i) < 1 && x < 2 in
            r.out.(k) <- (if is_low then busied x (k mod width) else i)) );
    ( "what gated loads read, or their other values",
      rowwise [ write out cell gated_sum ],
      fun r -> each_cell (fun i k -> r.out.(k) <- gated_summed r i k) );
    ( "what loads read that a gate keeps from past the end",
      rowwise [ write out cell far_sum ],
      fun r -> each_cell (fun i k -> r.out.(k) <- far_summed r i k) );
    ( "what such loads read, where a cell lets it through",
      rowwise [ write out (if_ in_cell cell) far_sum ],
      fun r ->
        each_cell (fun i k -> if r.b.(k) < 2 then r.out.(k) <- far_summed r i k)
    );
    ( "what such loads read, by a gated store and one of every cell",
      rowwise
        [
          write out (if_ in_cell cell) far_sum;
          write other cell O.(far_sum + far_sum);
        ],
      fun r ->
        each_cell (fun i k ->
            let x = far_summed r i k in
            if r.b.(k) < 2 then r.out.(k) <- x;
            r.other.(k) <- x + x) );
    ( "a little of one of two values, by several stores",
      rowwise little,
      fun r ->
        each_cell (fun i k ->
            let j = k mod width and x = r.b.(k) in
            r.out.(k) <- (if r.a.(i) < 1 then somed x j else i);
            r.other.(k) <- (if r.a.(i) < 1 then somed i x else j)) );
  ]

(* The sum of [x] over [loop] in the buffer [acc], started in the loops
   [around]: its step, and the sum once [ended], the last effect of the loop. *)
let sum acc ~around loop x =
  let start =
    write (if around = [] then acc else Ops.after acc around) zero zero
  in
  let acc' = Ops.after acc ((start :: around) @ [ loop ]) in
  let step = write acc' zero O.(read acc' zero + x) in
  (step, fun ended -> read (Ops.after acc [ ended ]) zero)

let sum_of f n = List.fold_left (fun s k -> s + f k) 0 (List.init n Fun.id)
let cell_of i j = (i * width) + j

(* The sum of the rows up to each, stored where the row's gate holds. *)
let running addrspace =
  let step, total = sum (scratch ~addrspace 1) ~around:[] i (read b i) in
  kernel [ over i [ write out (if_ in_row i) (busy (total step) i) ] ]

let ran r =
  each rows (fun i ->
      if r.a.(i) < 1 then
        r.out.(i) <- busied (sum_of (fun k -> r.b.(k)) (i + 1)) i)

let carried =
  [
    ("a running sum in a register", running Reg, ran);
    ("a running sum in memory", running Local, ran);
    ( "a running sum beside what each trip starts",
      (* element 0 starts anew on each trip, and element 1 runs on *)
      (let acc = scratch 2 in
       let one = i32 1 in
       let start = Ops.after acc [ write acc one zero; i ] in
       let fresh = Ops.after start [ write start zero (read b i) ] in
       let step = write fresh one O.(read fresh one + read fresh zero) in
       let total = read (Ops.after acc [ step ]) one in
       kernel [ over i [ write out (if_ in_row i) (busy total i) ] ]),
      ran );
    ( "the last cell that a trip's gate let in",
      (let acc = scratch 1 in
       let start = Ops.after acc [ write acc zero zero; i ] in
       let step = write start (if_ O.(read b i < i32 2) zero) i in
       let last = read (Ops.after acc [ step ]) zero in
       kernel [ over i [ write out (if_ in_row i) (busy last i) ] ]),
      fun r ->
        let last = ref 0 in
        each rows (fun i ->
            if r.b.(i) < 2 then last := i;
            if r.a.(i) < 1 then r.out.(i) <- busied !last i) );
    ( "a sum of each row",
      (let step, total = sum (scratch 1) ~around:[ i ] j (read b cell) in
       kernel [ over i [ write out (if_ in_row i) (total (over j [ step ])) ] ]),
      fun r ->
        each rows (fun i ->
            if r.a.(i) < 1 then
              r.out.(i) <- sum_of (fun j -> r.b.(cell_of i j)) width) );
  ]

(* Stores of [other] that no loop lists, and that only the work of a gated store
   reads. *)
let set = write other cell (i32 7)
let filled r = each_cell (fun _ k -> r.other.(k) <- 7)

let alongside =
  let place = if_ in_row cell in
  [
    ( "a store of every cell in the gated store's loop",
      rowwise [ write out place (read (Ops.after other [ set ]) place) ],
      fun r ->
        filled r;
        each_cell (fun i k -> if r.a.(i) < 1 then r.out.(k) <- 7) );
    ( "a store of every cell in the loop of a sum",
      (let x = read (Ops.after other [ set ]) cell in
       let step, total = sum (scratch 1) ~around:[ i ] j x in
       kernel [ over i [ write out (if_ in_row i) (total (over j [ step ])) ] ]),
      fun r ->
        filled r;
        each rows (fun i -> if r.a.(i) < 1 then r.out.(i) <- 7 * width) );
    ( "a store of every cell in a loop of its own",
      (let left = read (Ops.after other [ over j [ set ] ]) (if_ in_row i) in
       kernel [ over i [ write out (if_ in_row i) (busy left i) ] ]),
      fun r ->
        filled r;
        each rows (fun i -> if r.a.(i) < 1 then r.out.(i) <- busied 7 i) );
  ]

let placed =
  [
    ( "registers that a column places",
      (let acc = scratch 4 in
       let k = range 4 2 and k' = range 4 3 in
       let start = Ops.after acc [ over k [ write acc k zero ]; i ] in
       let place = if_ in_row O.(read b i % i32 4) in
       let step = write start place O.(read start place + i32 1) in
       let total = read (Ops.after acc [ over i [ step ] ]) k' in
       kernel [ over k' [ write out k' total ] ]),
      fun r ->
        Array.fill r.out 0 4 0;
        each rows (fun i ->
            let k = r.b.(i) mod 4 in
            if r.a.(i) < 1 then r.out.(k) <- r.out.(k) + 1) );
    ( "a loop of one trip or none that counts",
      (let r =
         Ops.range ~dtype:Int32 (Sym (Ops.where in_row (i32 1) zero)) [ 2 ]
       in
       kernel [ over i [ over r [ write out O.(i + r) O.(r + read b i) ] ] ]),
      fun r -> each rows (fun i -> if r.a.(i) < 1 then r.out.(i) <- r.b.(i)) );
  ]

(* Threads *)

(* A warp's, as a product across threads needs. *)
let threads = width
let thread = Ops.range ~axis_type:Warp ~dtype:Int32 (Int threads) [ 2 ]
let own = O.((i * i32 width) + thread)

(* The sum of what each thread of a row leaves for the others, [x], which each
   may make. [closes] is whether the threads' range ends once they left it. *)
let sum_of_staged ?(closes = true) x =
  let shared =
    Shape.placeholder ~slot:8 ~addrspace:Local [ threads ] Dtype.Int32
  in
  let leave = write (Ops.after shared [ i ]) thread x in
  let left = if closes then over thread [ leave ] else leave in
  let shared = Ops.after shared [ Ops.barrier [ left ] ] in
  let step, total = sum (scratch 1) ~around:[ i ] j (read shared j) in
  total (over j [ step ])

type who = One | Each
type gate = Always | Of_row | Of_element | Of_sum
type value = Sum | Element | Both

(* In each row, one thread stores at the row's number, or each at its cell: a
   store that names no thread is one's. Both [out] and [other] have a gate and a
   value of their own. *)
let threads_kernel (who, (to_out, to_other)) =
  let place = match who with One -> i | Each -> own in
  let x = read b place in
  let left = some (read b own) thread in
  let total = sum_of_staged ~closes:(who = One) left in
  let store buf (gate, value) =
    let place =
      match gate with
      | Always -> place
      | Of_row -> if_ in_row place
      | Of_element -> if_ O.(x < i32 2) place
      | Of_sum -> if_ O.(total land i32 1 < i32 1) place
    in
    write buf place
      (match value with
      | Sum -> busy total i
      | Element -> busy x i
      | Both -> O.(total + busy x i))
  in
  let stores = [ store out to_out; store other to_other ] in
  kernel [ over i (if who = One then stores else [ over thread stores ]) ]

let threads_stored (who, (to_out, to_other)) r =
  let store i total place buf (gate, value) =
    let x = r.b.(place) in
    let holds =
      match gate with
      | Always -> true
      | Of_row -> r.a.(i) < 1
      | Of_element -> x < 2
      | Of_sum -> total land 1 < 1
    in
    if holds then
      buf.(place) <-
        (match value with
        | Sum -> busied total i
        | Element -> busied x i
        | Both -> total + busied x i)
  in
  each rows (fun i ->
      let total = sum_of (fun t -> somed r.b.(cell_of i t) t) threads in
      let at place =
        store i total place r.out to_out;
        store i total place r.other to_other
      in
      if who = One then at i else each threads (fun t -> at (cell_of i t)))

(* What they write *)

let machine = { Toy.general = 18; vector = 4 }

let toy =
  Toy.renderer ~wrap:(Allocation.checked ~sets_flags:Toy.sets_flags) machine

let listed k = Ops.src (Ops.nth (Codegen.linearize k toy) 1)

let contents =
  let values n = Gen.array ~size:(Gen.constant n) (Gen.int_range 0 3) in
  Gen.pair (values rows) (Gen.pair (values cells) (values cells))

(* The kernel of [lines], run by [threads] on drawn contents, stores what
   [define] does. *)
let stores ?threads lines define (a, (b, stored)) =
  let held = Array.map (fun n : Dtype.value -> `Int (Bigint.of_int n)) in
  let r = { a; b; out = Array.copy stored; other = Array.make cells 0 } in
  let inputs =
    [ (1, held a); (2, held b); (3, held r.out); (4, held r.other) ]
  in
  let out = held r.out and other = held r.other in
  let keep (s : Toy.store) =
    (if s.slot = 3 then out else other).(s.element) <- s.value
  in
  List.iter keep (Toy.run ?threads ~inputs lines);
  define r;
  cover "a row in" (Array.exists (fun n -> n < 1) a);
  cover "a row left out" (Array.exists (fun n -> n >= 1) a);
  equal ~msg:"out" (array Dtypes.value) (held r.out) out;
  equal ~msg:"other" (array Dtypes.value) (held r.other) other

let writes (name, k, define) =
  let lines = lazy (listed k) in
  prop name ~count:40 contents (fun drawn ->
      stores (Lazy.force lines) define drawn)

let threads_write =
  let one_of names =
    Gen.of_list
      ~pp:(fun ppf x -> Format.pp_print_string ppf (List.assoc x names))
      (List.map fst names)
  in
  let who = one_of [ (One, "one thread"); (Each, "each thread") ]
  and gate =
    one_of
      [
        (Always, "always");
        (Of_row, "by row");
        (Of_element, "by element");
        (Of_sum, "by the sum");
      ]
  and value = one_of [ (Sum, "the sum"); (Element, "it"); (Both, "both") ] in
  let store = Gen.pair gate value in
  prop "each store where its gate holds, of what all of them left"
    (Gen.pair (Gen.pair who (Gen.pair store store)) contents)
    (fun (((who, (to_out, to_other)) as drawn), given) ->
      let sums (_, value) = value <> Element in
      let gated (gate, _) = gate <> Always in
      cover "one thread's sum" (who = One && sums to_out && not (sums to_other));
      cover "one thread's sum, gated" (who = One && sums to_out && gated to_out);
      cover "each thread's sum, gated"
        (who = Each && sums to_out && gated to_out);
      cover "a sum for both stores" (sums to_out && sums to_other);
      cover "one thread's, gated by the sum" (who = One && fst to_out = Of_sum);
      cover "each thread's, gated by the sum" (who = Each && fst to_out = Of_sum);
      let lines = listed (threads_kernel drawn) in
      stores ~threads lines (threads_stored drawn) given)

(* What is in a branch *)

let nodes k = Ops.toposort ~calls:Skip (Codegen.full_rewrite_to_sink k toy)

(* Of a kernel whose store names a thread that the group's sum has closed, as
   one that a plan groups does by then: a kernel to compile closes it after. *)
let grouped_nodes k = Ops.toposort ~calls:Skip (Branches.split k)

let branches nodes =
  List.filter (fun u -> Option.is_some (Isa.branch_condition u)) nodes

let gates nodes =
  let is_gated u =
    (Ops.is Op.Load u || Ops.is Op.Store u) && List.length (Ops.src u) = 3
  in
  List.length (List.filter is_gated nodes)

let runs_in r u = Ops.Nodes.mem r (Ops.ranges u)

let shape ?(nodes = nodes) name k ~branches:n ~gates:left check =
  test name (fun () ->
      let nodes = nodes k in
      let found = branches nodes in
      equal int ~msg:"branches" n (List.length found);
      equal int ~msg:"gates" left (gates nodes);
      check nodes found)

let any _ _ = ()

(* The threads of a workgroup each run a range at a number of their own: it is
   no loop, so nothing that can start in a branch. *)
let around_threads () =
  let x = read b own in
  let st = Ops.store ~gate:in_row (at out own) (busy x x) in
  let split = Branches.split (kernel [ over i [ over thread [ st ] ] ]) in
  let nodes = Ops.toposort ~calls:Skip split in
  let found = branches nodes in
  equal int ~msg:"branches" 1 (List.length found);
  equal int ~msg:"the threads' range as it was" 1
    (List.length (List.filter (( == ) thread) nodes));
  let is_access u =
    (Ops.is Op.Load u || Ops.is Op.Store u) && runs_in thread u
  in
  let accesses = List.filter is_access nodes in
  equal int ~msg:"accesses" 2 (List.length accesses);
  equal bool ~msg:"each in the branch" true
    (List.for_all (runs_in (List.hd found)) accesses)

(* Each thread runs the loop at the same numbers, and one stores the sum. *)
let of_one_thread () =
  let total = sum_of_staged (read b own) in
  let st = Ops.store ~gate:(Ops.eq thread zero) (at out i) total in
  let split = Branches.split (kernel [ over i [ st ] ]) in
  let nodes = Ops.toposort ~calls:Skip split in
  let found = branches nodes in
  equal int ~msg:"branches" 1 (List.length found);
  let loops = List.filter (Ops.is Op.End) nodes in
  equal int ~msg:"loops in the branch" 1
    (List.length (List.filter (runs_in (List.hd found)) loops))

(* The sum of what [x] is in each thread, which every thread adds up. *)
let sum_of_group x =
  let shared =
    Shape.placeholder ~slot:8 ~addrspace:Local [ threads ] Dtype.Int32
  in
  let left = over thread [ write shared thread x ] in
  let shared = Ops.after shared [ Ops.barrier [ left ] ] in
  let step, total = sum (scratch 1) ~around:[] j (read shared j) in
  total (over j [ step ])

(* A foreseen gate on one store or more, by what a branch around them spares:
   one in a kernel of one thread a workgroup, on the count of a loop, and one
   that threads part at, on their number. What the other gate loads is read
   outside too, so that no branch spares it. *)
let spared =
  let st ?gate b u = Ops.store ?gate (at b u) in
  let one = i32 1 in
  let kernels =
    [
      ("a store", (fun u g _ -> [ st ~gate:g out u one ]), 1);
      ("a store of a load", (fun u g _ -> [ st ~gate:g out u (read b u) ]), 2);
      ( "two stores",
        (fun u g _ -> [ st ~gate:g out u one; st ~gate:g other u one ]),
        2 );
      ( "a store of a load that keeps a gate",
        (fun u _ g' -> [ st ~gate:g' out u (read b u) ]),
        1 );
      ( "a store where what it may write says",
        (fun u _ _ ->
          let place = read out u in
          [ st ~gate:O.(place < i32 rows) out place one ]),
        1 );
      ( "a store to shared memory",
        (fun u g _ -> [ st ~gate:g (scratch ~addrspace:Local rows) u one ]),
        0 );
      ( "a store of a load from shared memory",
        (fun u g _ ->
          [ st ~gate:g out u (read (scratch ~addrspace:Local rows) u) ]),
        1 );
      ("a store that keeps a gate", (fun u _ g' -> [ st ~gate:g' out u one ]), 0);
    ]
  in
  let made u stores =
    let gate = O.(one < u) in
    let both = Ops.(O.( land ) gate O.(read a u < one)) in
    let always = st (buffer 5 rows) u (read a u) in
    Branches.split (kernel [ over u (always :: stores u gate both) ])
    |> Ops.toposort ~calls:Skip |> branches |> List.length
  in
  let check (name, stores, n) =
    test (Printf.sprintf "%s spares %d" name n) (fun () ->
        equal int ~msg:"branches of one thread"
          (Bool.to_int (n > 0))
          (made i stores);
        equal int ~msg:"branches that threads part at"
          (Bool.to_int (n > 1))
          (made thread stores))
  in
  List.map check kernels

let around =
  [
    test "a gate that threads share is around none of their ranges"
      around_threads;
    test "a loop that threads run alike is in the branch of the one that stores"
      of_one_thread;
    shape "a store of what a selection gives each thread alike is two"
      (let is_low = O.(read a zero < i32 1) in
       let x = Ops.where is_low (busy (read b thread) thread) zero in
       kernel [ over thread [ write out thread x ] ])
      ~branches:2 ~gates:0 any;
    shape "so is one that a single thread stores of its group's sum"
      (let total = sum_of_group (read b thread) in
       let is_low = O.(read a zero < i32 1) in
       kernel
         [ write out zero (Ops.where is_low (busy total (read a zero)) total) ])
      ~branches:3 ~gates:0 any;
    shape ~nodes:grouped_nodes
      "a selection of what threads left behind a barrier leaves them none"
      (let total = sum_of_group (busy (read b thread) thread) in
       let is_low = O.(read a zero < i32 1) in
       kernel [ write out thread (Ops.where is_low total zero) ])
      ~branches:0 ~gates:0 any;
    shape ~nodes:grouped_nodes
      "a gate on the group's sum is the same for each thread"
      (let total = sum_of_group (read b thread) in
       kernel [ Ops.store ~gate:O.(total < i32 9) (at out thread) (i32 1) ])
      ~branches:1 ~gates:0 any;
    shape "a store of a selection that runs once stays"
      (let is_low = O.(read a zero < i32 1) in
       let x = Ops.where is_low (busy (read b zero) (read b (i32 1))) zero in
       kernel [ write out zero x ])
      ~branches:0 ~gates:0 any;
    shape "a gate that each thread loads selects the address"
      (let place = if_ O.(read b thread < i32 2) thread in
       kernel [ over thread [ write out place (i32 1) ] ])
      ~branches:0 ~gates:1 any;
    shape "a gate that threads load along the first of two axes selects too"
      (let beside = Ops.range ~axis_type:Local ~dtype:Int32 (Int rows) [ 3 ] in
       let place = O.((beside * i32 width) + thread) in
       let gated = if_ O.(read b thread < i32 2) place in
       kernel [ over beside [ over thread [ write out gated (i32 1) ] ] ])
      ~branches:0 ~gates:1 any;
    shape "a gate that a loop does not change is around the loop"
      (rowwise (adds in_row))
      ~branches:1 ~gates:0
      (fun nodes found ->
        let loops = List.filter (Ops.is Op.End) nodes in
        let inner = List.filter (runs_in (List.hd found)) loops in
        equal int ~msg:"loops in the branch" 1 (List.length inner));
    shape "a branch is in that of the loop around it"
      (rowwise (copies Ops.(O.( land ) in_row in_cell)))
      ~branches:2 ~gates:0
      (fun _ found ->
        match found with
        | [ r; r' ] ->
            equal bool ~msg:"one in the other" true
              (runs_in r r' || runs_in r' r)
        | _ -> ());
    shape "a loop that only a gated store reads is in its branch"
      (let _, k, _ = List.nth carried 4 in
       k)
      ~branches:1 ~gates:0
      (fun nodes found ->
        let is_read u =
          Ops.is Op.Load u && Option.is_some (Isa.register_of (Ops.nth u 0))
        in
        equal bool ~msg:"each read of the register is in the branch" true
          (List.for_all (runs_in (List.hd found)) (List.filter is_read nodes)));
    shape "a gate on the place stored to is a branch"
      (let _, k, _ = List.nth gated 4 in
       k)
      ~branches:1 ~gates:0 any;
    shape "stores share a branch where what both gates ask holds"
      (let _, k, _ = List.nth gated 5 in
       k)
      ~branches:1 ~gates:1
      (fun nodes found ->
        let is_write u =
          Ops.is Op.Store u && Ops.addrspace (Ops.nth u 0) <> Some Dtype.Reg
        in
        equal bool ~msg:"both stores in it" true
          (List.for_all (runs_in (List.hd found)) (List.filter is_write nodes)));
    shape
      "a store's gate on its place is a branch, and one on what it holds stays"
      (let _, k, _ = List.nth gated 7 in
       k)
      ~branches:1 ~gates:1
      (fun nodes found ->
        let reaches_out u =
          (Ops.is Op.Load u || Ops.is Op.Store u)
          && (Ops.param_arg_of (Ops.buf_uop (Ops.nth u 0))).slot = 3
        in
        equal bool ~msg:"the load and the store in it" true
          (List.for_all
             (runs_in (List.hd found))
             (List.filter reaches_out nodes)));
    shape "a part of a gate that leaves out the store alone is no branch"
      (let place = if_ Ops.(O.( land ) of_count in_row) i in
       kernel [ over i [ write out place i; write other i (read a i) ] ])
      ~branches:0 ~gates:1 any;
    shape "a part of a gate that leaves out a register's load is no branch"
      (let acc = scratch 2 in
       let start = Ops.after acc [ write acc zero zero; i ] in
       let start = Ops.after start [ write start (i32 1) zero ] in
       let step k = write start k O.(read start k + read b cell) in
       let sums = Ops.after acc [ over j [ step zero; step (i32 1) ] ] in
       let is_low = O.(read sums zero < i32 9) in
       let place = if_ Ops.(O.( land ) of_count is_low) i in
       kernel
         [ over i [ write out place i; write other i (read sums (i32 1)) ] ])
      ~branches:0 ~gates:1 any;
    shape "a clause left to the gate is no branch around the one made"
      (let place = if_ Ops.(O.( land ) of_count in_row) i in
       let x = read b (if_ of_count i) in
       kernel [ over i [ write out place x; write other i (read a i) ] ])
      ~branches:1 ~gates:1 any;
    shape "a gate on the count of a loop is a branch"
      (kernel [ over i [ write out (if_ of_count i) (read b i) ] ])
      ~branches:1 ~gates:0 any;
    shape "a gate on other values that skips little selects the address"
      (rowwise [ write out (if_ in_cell cell) (i32 1) ])
      ~branches:0 ~gates:1 any;
    shape "a gated store to a register keeps its gate"
      (let acc = scratch 1 in
       let start = Ops.after acc [ write acc zero zero; i ] in
       let step = write start (if_ of_count zero) i in
       let last = read (Ops.after acc [ over i [ step ] ]) zero in
       kernel [ write out zero last ])
      ~branches:0 ~gates:1 any;
    shape "a store of a selection that a loop does not change is two"
      (rowwise [ write out cell (chosen (busy (read b cell) j) zero) ])
      ~branches:2 ~gates:0 any;
    shape "what a side leaves only constants to folds"
      (let x = chosen (busy (read b cell) j) (i32 7) in
       rowwise [ write out cell (Ops.where O.(x < zero) O.(x lxor i32 100) x) ])
      ~branches:2 ~gates:0
      (fun nodes _ ->
        let folds u =
          Op.Set.mem (Ops.op u) Op.Set.elementwise
          && (not (Ops.is_literal u))
          && List.for_all Ops.is_literal (Ops.src u)
        in
        equal int ~msg:"operations on constants" 0
          (List.length (List.filter folds nodes)));
    shape "a store of a selection that reads for one side is two"
      (let column k = read (buffer (5 + k) cells) j in
       let total =
         List.fold_left O.( + ) (column 0)
           (List.init 4 (fun k -> column (k + 1)))
       in
       rowwise [ write out cell (chosen total zero) ])
      ~branches:2 ~gates:0 any;
    shape "a store over what its selection reads is two, after the load"
      (rowwise [ write out cell (chosen (busy (read out cell) j) zero) ])
      ~branches:2 ~gates:0
      (fun nodes found ->
        let is_read u =
          Ops.is Op.Load u
          && (Ops.param_arg_of (Ops.buf_uop (Ops.nth u 0))).slot = 3
        in
        let reads = List.filter is_read nodes in
        greater int ~msg:"loads" ~than:0 (List.length reads);
        let in_branch u = List.exists (fun r -> runs_in r u) found in
        equal int ~msg:"loads in a branch" 0
          (List.length (List.filter in_branch reads)));
    shape "a selection that a loop changes stays"
      (let x = read b cell in
       rowwise [ write out cell (Ops.where in_cell (busy x j) zero) ])
      ~branches:0 ~gates:0 any;
    shape "a selection of the place that a load reads stays"
      (rowwise [ write out cell (read b (chosen (busy j cell) j)) ])
      ~branches:0 ~gates:0 any;
    shape "what selects the place that a load reads counts for no split"
      (let far = read b (chosen (busy j cell) j) in
       rowwise [ write out cell O.(chosen (read b cell) zero + far) ])
      ~branches:0 ~gates:0 any;
    shape "a selection that a loop changes in part is two, by the other part"
      (rowwise [ write out cell (chosen_twice (busy (read b cell) j) zero) ])
      ~branches:2 ~gates:0 any;
    shape "stores of selections that leave out enough together are two each"
      (rowwise little) ~branches:2 ~gates:0 any;
    (let is_low = O.(read b i < i32 2) in
     let x = read b cell in
     let most = Ops.where is_low (busy (busy x j) i) zero in
     let first = write out cell O.(most + chosen (x + j) zero) in
     let left = read (Ops.after out [ first ]) cell in
     let second = write other cell (chosen (busy left j) zero) in
     shape "what a store computes counts for no selection of what it leaves"
       ~nodes:grouped_nodes (rowwise [ second ]) ~branches:4 ~gates:0
       (fun _ found ->
         let is_by c r =
           Option.equal ( == ) (Isa.branch_condition r) (Some c)
         in
         equal int ~msg:"branches by the first store's own selection" 1
           (List.length (List.filter (is_by is_low) found))));
    shape "a store of what loads read under its own gate is one"
      (rowwise [ write out (if_ in_row cell) far_sum ])
      ~branches:1 ~gates:0 any;
    shape "a selection that leaves out little stays"
      (rowwise [ write out cell (chosen (read b cell) zero) ])
      ~branches:0 ~gates:0 any;
  ]

(* The conditions that the selections of a drawn value select by: three, and
   both of the first two. *)
let flags =
  let low k = O.(read a i < i32 k) in
  [ low 1; low 2; low 3; Ops.(O.( land ) (low 1) (low 2)) ]

(* One more value of those before it, counted from the last: what a flag selects
   of two, one computed on, or their sum. *)
type step = Select of int * int * int * int | Total of int * int

let step =
  let open Gen in
  let nth = int_range 0 3 in
  let pp ppf = function
    | Select (flag, more, on, off) ->
        Format.fprintf ppf "select %d (%d on %d) %d" flag more on off
    | Total (x, y) -> Format.fprintf ppf "%d + %d" x y
  in
  with_pp pp
  @@ one_of
       [
         map
           (fun ((flag, more), (on, off)) -> Select (flag, more, on, off))
           (pair (pair nth (int_range 0 9)) (pair nth nth));
         map (fun (x, y) -> Total (x, y)) (pair nth nth);
       ]

(* The values of the steps [drawn], the last first. *)
let values_of drawn =
  let add xs v =
    let nth n = List.nth xs (n mod List.length xs) in
    let x =
      match v with
      | Total (x, y) -> O.(nth x + nth y)
      | Select (flag, more, on, off) ->
          let step x k = O.(x lxor (j + i32 k)) in
          let on = List.fold_left step (nth on) (List.init more succ) in
          Ops.where (List.nth flags flag) on (nth off)
    in
    x :: xs
  in
  List.fold_left add [ read b cell; read b i ] drawn

let clauses_of c = Ops.split_uop c Op.And
let same = List.equal ( == )

let selects clauses u =
  Ops.is Op.Where u && same clauses (clauses_of (Ops.nth u 0))

(* The nodes of the kernel of [nodes] that compute for its selections by
   [clauses] alone, these among them. *)
let alone nodes clauses =
  let alone = Ops.Tbl.create 64 in
  let visit u =
    let readers = List.filter (fun v -> List.memq u (Ops.src v)) nodes in
    let is_read_alone =
      readers <> [] && List.for_all (Ops.Tbl.mem alone) readers
    in
    if selects clauses u || (is_read_alone && not (List.memq u clauses)) then
      Ops.Tbl.replace alone u ()
  in
  List.iter visit (List.rev nodes);
  List.filter (Ops.Tbl.mem alone) nodes

(* Those of them that are operations of the loop over [j]. *)
let left_out nodes clauses =
  let is_work u =
    runs_in j u && (Ops.is Op.Load u || Op.Set.mem (Ops.op u) Op.Set.elementwise)
  in
  List.length (List.filter is_work (alone nodes clauses))

let least_left_out = 8

let most_left_out =
  prop "each store selects by what leaves out most" ~count:300
    (Gen.pair (Gen.list ~size:(Gen.int_range 1 12) step) (Gen.int_range 0 3))
    (fun (drawn, n) ->
      let values = values_of drawn in
      let stored =
        [
          (out, List.hd values);
          (other, List.nth values (n mod List.length values));
        ]
      in
      let k = rowwise (List.map (fun (buf, x) -> write buf cell x) stored) in
      let nodes = Ops.toposort ~calls:Skip in
      let split = nodes (Branches.split k) in
      let work = left_out (nodes k) in
      let is_inside c c' =
        let alone = alone (nodes k) c' in
        (not (same c c'))
        && List.for_all (Fun.flip List.memq alone)
             (List.filter (selects c) (nodes k))
      in
      let check (buf, x) =
        let selected =
          List.filter (Ops.is Op.Where) (nodes x)
          |> List.map (fun u -> clauses_of (Ops.nth u 0))
        in
        let is_stored u =
          Ops.is Op.Store u && Ops.buf_uop (Ops.nth u 0) == Ops.buf_uop buf
        in
        let stores = List.filter is_stored split in
        let conditions =
          List.filter (fun r -> List.exists (runs_in r) stores) (branches split)
          |> List.map (fun r ->
              clauses_of (Option.get (Isa.branch_condition r)))
        in
        let chosen =
          List.filter (fun c -> List.exists (same c) conditions) selected
        in
        let most cs = List.fold_left (fun n c -> Int.max n (work c)) 0 cs in
        let n = most selected in
        cover "a store split" (n >= least_left_out);
        cover "a store kept that selects" (selected <> [] && n < least_left_out);
        cover "several to choose from"
          (List.length
             (List.filter (fun c -> work c >= least_left_out) selected)
          > 1);
        cover "one in what another leaves out, of work enough"
          (List.exists
             (fun c ->
               work c >= least_left_out && List.exists (is_inside c) selected)
             selected);
        equal int ~msg:"operations left out"
          (if n >= least_left_out then n else 0)
          (most chosen);
        equal int ~msg:"stores"
          (if n >= least_left_out then 2 else 1)
          (List.length stores)
      in
      List.iter check stored)

(* Kernels that have a branch to choose, and kernels that have none. *)
let to_split =
  let row_of x = rowwise [ write out cell x ] in
  let far = busy (read b cell) j in
  let step =
    let acc = scratch 1 in
    let start = Ops.after acc [ write acc zero zero; i ] in
    let step = Ops.store ~gate:of_count (at start zero) i in
    read (Ops.after acc [ over i [ step ] ]) zero
  in
  let is name expected k =
    test name (fun () ->
        equal bool expected (Branches.splits k);
        equal bool ~msg:"with its effects pinned" expected
          (Branches.splits (Simplify.pin_effects k)))
  in
  [
    is "a gated store" true
      (rowwise [ Ops.store ~gate:in_row (at out cell) (i32 1) ]);
    is "a store of a selection that a loop does not change" true
      (row_of (chosen far zero));
    is "a store that has no gate and selects nothing" false (row_of far);
    is "a store of a selection that a loop changes" false
      (row_of (Ops.where in_cell far zero));
    is "a store of a selection that leaves out little" false
      (row_of (chosen (read b cell) zero));
    is "a gated store to a register" false (kernel [ write out zero step ]);
  ]

(* What the threads of a group run together *)

let products nodes = List.filter (Ops.is Op.Wmma) nodes

(* The finished list of the kernel [k] for [ren], and how many of its products
   stand between a jump ahead and its label, where the threads that jump do not
   run them. *)
let products_skipped k ren =
  let lines = Ops.src (Ops.nth (Codegen.linearize k ren) 1) in
  let target u = List.nth_opt (Ops.src_without_body u) 0 in
  let is_product u = Isa.code u = Some "WMMA.4" || Isa.code u = Some "WMMA.8" in
  let visit (ahead, skipped) u =
    let is_here place = Isa.is_label u && target u = Some place in
    let ahead = List.filter (fun place -> not (is_here place)) ahead in
    if Isa.code u = Some "jge" then (Option.get (target u) :: ahead, skipped)
    else if is_product u && ahead <> [] then (ahead, skipped + 1)
    else (ahead, skipped)
  in
  (lines, snd (List.fold_left visit ([], 0) lines))

(* Stores what an element of a product gives, of factors that each thread
   computes. A gate is on the store where the kernel is [lowered], and on its
   place before. *)
let product_kernel ~lowered (gate, (factor, value)) =
  let gate_of = function
    | `None -> None
    | `Of_row -> Some in_row
    | `Of_cell -> Some in_cell
  in
  let either gate x y =
    Option.fold (gate_of gate) ~none:x ~some:(fun g -> Ops.where g x y)
  in
  let load k = read (buffer (5 + k) cells) cell in
  let elements = List.init 4 (fun k -> either factor (busy (load k) j) zero) in
  let factors = Shape.stack elements in
  let acc = Shape.stack (List.init 4 i32) in
  let product = Ops.wmma factors factors ~acc ~dims:(4, 4, 4) ~threads:4 in
  let stored = either value (busy (Ops.index product [ zero ]) j) zero in
  let store =
    match gate_of gate with
    | Some gate when not lowered -> write out (if_ gate cell) stored
    | gate -> Ops.store ?gate (at out cell) stored
  in
  rowwise [ store ]

let gate_name = function
  | `None -> "none"
  | `Of_row -> "of the row"
  | `Of_cell -> "of the cell"

let gate =
  Gen.of_list
    ~pp:(fun ppf g -> Format.pp_print_string ppf (gate_name g))
    [ `None; `Of_row; `Of_cell ]

let products_stay =
  prop "each product stays as it was, for every thread"
    (Gen.pair gate (Gen.pair gate gate))
    (fun ((gate, (factor, value)) as drawn) ->
      let k = product_kernel ~lowered:true drawn in
      let nodes = Ops.toposort ~calls:Skip in
      let after = nodes (Branches.split k) in
      cover "a branch" (branches after <> []);
      cover "a factor selected" (factor <> `None);
      cover "a value selected" (value <> `None);
      cover "a gated store" (gate <> `None);
      equal int ~msg:"products" 1 (List.length (products after));
      equal bool ~msg:"on the same factors" true
        (List.equal ( == ) (products (nodes k)) (products after));
      let _, skipped =
        products_skipped (product_kernel ~lowered:false drawn) toy
      in
      equal int ~msg:"products that a jump skips" 0 skipped)

(* A product that threads leave in shared memory for a store that names none of
   them. *)
let staged_product =
  test "a product that the store finds in shared memory is before its branch"
    (fun () ->
      let elements = List.init 4 (fun k -> O.(read b own + i32 k)) in
      let factors = Shape.stack elements in
      let acc = Shape.stack (List.init 4 i32) in
      let product = Ops.wmma factors factors ~acc ~dims:(4, 4, 4) ~threads:4 in
      let total = sum_of_staged (Ops.index product [ zero ]) in
      let sink ~lowered =
        let value = busy total i in
        let store =
          if lowered then Ops.store ~gate:in_row (at out i) value
          else write out (if_ in_row i) value
        in
        kernel [ over i [ store ] ]
      in
      let nodes = Ops.toposort ~calls:Skip in
      let after = nodes (Branches.split (sink ~lowered:true)) in
      let found = branches after in
      equal int ~msg:"branches" 1 (List.length found);
      equal bool ~msg:"on the same factors" true
        (List.equal ( == ) [ product ] (products after));
      let ends = List.filter (Ops.is Op.End) after in
      equal int ~msg:"loops in the branch" 1
        (List.length (List.filter (runs_in (List.hd found)) ends));
      let _, skipped = products_skipped (sink ~lowered:false) toy in
      equal int ~msg:"products that a jump skips" 0 skipped)

(* Its 14 columns are padded to the core's 16, so that some threads of a group
   store fewer than others. *)
let padded_product =
  test "no thread skips a product padded to its core" (fun () ->
      let rows = 32 and columns = 14 and depth = 16 in
      let range n axis = Ops.range ~axis_type:Weak (Int n) [ axis ] in
      let r = range rows 0 and c = range columns 1 and k = range depth 2 in
      let factor slot n place =
        at (Shape.param ~shape:[ Int n ] slot Dtype.Float16) place
      in
      let term =
        Ops.mul
          (factor 1 (rows * depth) O.((r * Ops.int depth) + k))
          (factor 2 (depth * columns) O.((k * Ops.int columns) + c))
      in
      let sum = Ops.reduce (Ops.cast term Float32) Op.Add [ k ] in
      let place = O.((r * Ops.int columns) + c) in
      let out = Shape.param ~shape:[ Int (rows * columns) ] 0 Dtype.Float32 in
      let core = Opt.Tc { axis = 0; tc_select = -1; tc_opt = 2; use_tc = 1 } in
      let sink =
        Ops.sink
          ~kernel:(Ops.kernel_info ~name:"product" ~opts_to_apply:[ core ] ())
          [ Ops.end_ (Ops.store (at out place) sum) [ r; c ] ]
      in
      let target =
        {
          Helpers.Target.empty with
          device = "AMD";
          renderer = "HIP";
          arch = "gfx1201";
        }
      in
      let isa = Toy.isa { general = 24; vector = 32 } in
      let ren =
        Renderer.variant ~name:"toy" ~isa (Cstyle.without_compiler target)
      in
      let lines, skipped = products_skipped sink ren in
      let jumps u = Isa.code u = Some "jge" in
      greater int ~msg:"branches" ~than:0
        (List.length (List.filter jumps lines));
      equal int ~msg:"products that a jump skips" 0 skipped)

let () =
  let table name kernels = group name (List.map writes kernels) in
  exit
  @@ run "Branches"
       [
         table "a gate lets through" gated;
         table "a gated store finds" carried;
         table "what a gate leaves out still runs" alongside;
         table "other gates and bounds" placed;
         table "a store of" selections;
         group "a branch" around;
         group "a foreseen gate on" spared;
         group "a kernel to split has" to_split;
         group "of several selections" [ most_left_out ];
         group "a group's threads"
           [ products_stay; staged_product; padded_product; threads_write ];
       ]
