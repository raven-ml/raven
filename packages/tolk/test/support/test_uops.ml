open Windtrap
open Tolk

let cpu = "CPU"

(* numbered_like *)

type kind = Buffer | Alloc

let kind =
  Testable.make ~equal:( = ) ~pp:(fun ppf k ->
      Format.pp_print_string ppf
        (match k with Buffer -> "Buffer" | Alloc -> "Alloc"))

let storage_of kind slot =
  match kind with
  | Buffer -> Ops.new_buffer ~slot cpu 4 Dtype.Float32
  | Alloc -> Shape.alloc ~slot ~device:cpu [ Int 4 ] Float32

(* [graph places slots] is a sink of storage, the [i]th of the kind [places.(i)]
   names in [slots.(i)], at the top or, where [places.(i)] says so, in the body
   of a call. *)
let graph places slots =
  let nodes =
    List.map2
      (fun (kind, in_body) slot -> (in_body, storage_of kind slot))
      places slots
  in
  let at body =
    List.filter_map (fun (b, n) -> if b = body then Some n else None) nodes
  in
  match at true with
  | [] -> Ops.sink (at false)
  | inner -> Ops.sink (at false @ [ Ops.call (Ops.sink inner) [] ])

(* The kind and slot of each storage of [u], in visit order. *)
let storage u =
  List.filter_map
    (fun n ->
      match Ops.op n with
      | Op.Buffer -> Some (Buffer, (Ops.param_arg_of n).slot)
      | Alloc -> Some (Alloc, (Ops.param_arg_of n).slot)
      | _ -> None)
    (Ops.toposort ~calls:Enter u)

(* One graph's places and two numberings of them, each of distinct slots, drawn
   from a few so that the numberings often share slots. *)
let numberings =
  Gen.(
    let* n = int_range 0 4 in
    let place = pair (map (fun b -> if b then Buffer else Alloc) bool) bool in
    let slots =
      map (List.filteri (fun i _ -> i < n)) (permutation [ 0; 1; 2; 3; 4 ])
    in
    triple (list ~size:(constant n) place) slots slots)

(* Whether some slot of [like] is [given]'s at another place of the same kind,
   and whether two such slots swap. *)
let crossings places like given =
  let n = List.length places in
  let crosses i j =
    i <> j
    && fst (List.nth places i) = fst (List.nth places j)
    && List.nth like i = List.nth given j
  in
  let pairs =
    List.concat_map
      (fun i -> List.init n (fun j -> (i, j)))
      (List.init n Fun.id)
  in
  ( List.exists (fun (i, j) -> crosses i j) pairs,
    List.exists (fun (i, j) -> crosses i j && crosses j i) pairs )

let renumbers (places, like, given) =
  let crosses, swaps = crossings places like given in
  cover "a slot of one graph is another's in the other" crosses;
  cover "two slots swap" swaps;
  cover "storage in a call body" (List.exists snd places);
  cover "both kinds"
    (List.mem Buffer (List.map fst places)
    && List.mem Alloc (List.map fst places));
  equal
    (list (pair kind int))
    (storage (graph places like))
    (storage (Uops.numbered_like (graph places like) (graph places given)))

let numbered_like =
  let two_buffers = [ (Buffer, false); (Buffer, false) ] in
  group "numbered_like"
    [
      prop
        "puts storage in the slots of like's of the same kind, in visit order"
        ~examples:
          [
            (* A swap and a chain, which a substitution to a fixed point cycled
               on and numbered wrong. *)
            (two_buffers, [ 4; 3 ], [ 3; 4 ]);
            (two_buffers, [ 4; 5 ], [ 3; 4 ]);
            ([ (Alloc, true); (Buffer, false) ], [ 1; 2 ], [ 3; 4 ]);
          ]
        numberings renumbers;
      cases "is u where the graphs make different numbers of storage of a kind"
        ~id:fst
        [
          ( "one more buffer",
            [ (Buffer, false); (Buffer, false); (Buffer, false) ] );
          ("as many in all, of other kinds", [ (Buffer, false); (Alloc, false) ]);
        ]
        (fun (_, places) ->
          let u = graph two_buffers [ 7; 8 ] in
          let like = graph places (List.init (List.length places) Fun.id) in
          equal Uops.uop u (Uops.numbered_like like u));
    ]

let () = exit (run "Uops" [ numbered_like ])
