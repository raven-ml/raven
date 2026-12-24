(* Which stores share a loop. *)

open Windtrap
open Tolk

(* Graphs of stores

   Each store fills a buffer of its own over a loop of its own. It adds up the
   shared stage it reads, if any, and an element of each earlier store's result
   it waits for. A store's result may be listed over a state of its storage that
   waits for an earlier store too, which the store itself does not read. *)

type store = { shares : int option; waits : int list; over : int option }

let pp ppf stores =
  let ints is = String.concat " " (List.map string_of_int is) in
  List.iteri
    (fun i { shares; waits; over } ->
      Format.fprintf ppf "%d: shares [%s], waits for [%s], over [%s]@." i
        (ints (Option.to_list shares))
        (ints waits)
        (ints (Option.to_list over)))
    stores

let store_at i =
  let open Gen in
  let earlier = int_range 0 (max 0 (i - 1)) in
  let+ shares =
    frequency
      [ (4, constant (Some 0)); (2, constant (Some 1)); (2, constant None) ]
  and+ waits = list ~size:(int_range 0 2) earlier
  and+ over = frequency [ (4, constant None); (1, option earlier) ] in
  if i = 0 then { shares; waits = []; over = None }
  else { shares; waits = List.sort_uniq Int.compare waits; over }

let stores =
  let open Gen in
  let rec draw i n =
    if i = n then constant []
    else
      let+ s = store_at i and+ rest = draw (i + 1) n in
      s :: rest
  in
  with_pp pp (bind (int_range 2 9) (draw 0))

let size = 4
let buffer () = Ops.new_buffer "CPU" size Float32

(* A stage each store may compute or read: the sums of a buffer's elements, each
   weighed by the stage's own index. *)
let shared_stage k =
  let i = Ops.range (Int size) [ 100 + k ] in
  let r = Ops.range (Int size) [ 200 + k ] in
  let term =
    Ops.O.(Ops.index (buffer ()) [ r ] * Ops.cast (i + int k) Float32)
  in
  Ops.stage
    ~opts:{ device = Some "CPU"; addrspace = Global; keep = Removable }
    (Ops.reduce term Op.Add [ r ])
    [ i ]

(* The graph of [stores], with the buffer of each. *)
let graph stores =
  let stages = Array.init 2 shared_stage in
  let results = Array.make (List.length stores) (Ops.int 0) in
  let add i { shares; waits; over } =
    let b = buffer () in
    let j = Ops.range (Int size) [ i ] in
    let shared = Option.map (fun k -> Ops.index stages.(k) [ j ]) shares in
    let read w = Ops.index results.(w) [ j ] in
    let terms = Option.to_list shared @ List.map read waits in
    let value = List.fold_left Ops.add (Ops.float ~dtype:Float32 1.) terms in
    let filled = Ops.end_ (Ops.store (Ops.index b [ j ]) value) [ j ] in
    let over = List.map (Array.get results) (Option.to_list over) in
    results.(i) <- Ops.after (Ops.after b over) [ filled ];
    b
  in
  let buffers = List.mapi add stores in
  (Ops.sink (Array.to_list results), buffers)

(* The stores each loop of [sink] holds, by the buffers they fill. *)
let loops sink buffers =
  let place st =
    let written = Ops.buf_uop (Ops.nth st 0) in
    Option.get (List.find_index (fun b -> Ops.buf_uop b == written) buffers)
  in
  let is_store u = Ops.op u = Op.Store in
  let held e =
    let body = Ops.nth e 0 in
    List.filter is_store (if is_store body then [ body ] else Ops.src body)
  in
  Ops.toposort ~calls:Skip sink
  |> List.filter (fun u -> Ops.op u = Op.End)
  |> List.map (fun e -> List.sort Int.compare (List.map place (held e)))

(* The loops [loops] that the loop [l] waits for: those that hold a store that
   one of [l]'s reads from or writes after. *)
let next stores loops l =
  let above i =
    let s = List.nth stores i in
    Option.to_list s.over @ s.waits
  in
  let stores_above = List.concat_map above l in
  List.filter (List.exists (fun i -> List.mem i stores_above)) loops

(* Whether [l] waits for [m], through other loops too. *)
let waits stores loops l m =
  let rec from seen = function
    | [] -> false
    | l :: rest when List.mem l seen -> from seen rest
    | l :: rest -> l = m || from (l :: seen) (next stores loops l @ rest)
  in
  from [] (next stores loops l)

let shares_unless_one_waits stores =
  let sink, buffers = graph stores in
  let made = loops (Loops.join_stores sink) buffers in
  let next = next stores made and waits = waits stores made in
  let stages l =
    List.sort_uniq compare (List.map (fun i -> (List.nth stores i).shares) l)
  in
  let reads_alike l m = stages l = stages m && stages l <> [ None ] in
  let pairs =
    List.concat_map (fun l -> List.map (fun m -> (l, m)) made) made
    |> List.filter (fun (l, m) -> l < m && reads_alike l m)
  in
  let through (l, m) =
    if waits l m then List.filter (fun k -> k <> m && waits k m) (next l)
    else List.filter (fun k -> k <> l && waits k l) (next m)
  in
  cover ~share:0.2 "stores share a loop"
    (List.exists (fun l -> List.length l > 1) made);
  cover ~share:0.1 "a loop waits for another of its stage through a third"
    (List.exists (fun p -> through p <> []) pairs);
  cover ~share:0.05 "a loop waits for another of its stage by two ways"
    (List.exists (fun p -> List.length (through p) > 1) pairs);
  let loop = list int in
  equal ~msg:"the stores" loop
    (List.init (List.length stores) Fun.id)
    (List.sort Int.compare (List.concat made));
  equal ~msg:"loops whose stores share no stage" (list loop) []
    (List.filter
       (fun l ->
         List.length l > 1 && (List.length (stages l) > 1 || stages l = [ None ]))
       made);
  equal ~msg:"loops that wait for themselves" (list loop) []
    (List.filter (fun l -> waits l l) made);
  equal ~msg:"loops of one stage, neither waiting for the other"
    (list (pair loop loop))
    []
    (List.filter (fun (l, m) -> not (waits l m || waits m l)) pairs)

let () =
  exit
  @@ run "Loops"
       [
         group "join_stores"
           [
             prop ~count:500
               "stores of one stage share a loop unless one waits for the other"
               stores shares_unless_one_waits;
           ];
       ]
