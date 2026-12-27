(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Lives, over drawn nests of loops and branches, against a search of the paths
   through their lines. *)

open Windtrap
open Tolk

(* What a line reads and writes, of [count] units. *)
let count = 3

type item = Line of int list * int list | Loop of nest | Branch of nest
and nest = item list

let rec pp_item ppf =
  let ints = Testable.pp Testable.(list int) in
  function
  | Line (reads, writes) ->
      Format.fprintf ppf "Line (%a, %a)" ints reads ints writes
  | Loop nest -> Format.fprintf ppf "Loop %a" pp_nest nest
  | Branch nest -> Format.fprintf ppf "Branch %a" pp_nest nest

and pp_nest ppf nest =
  let pp_sep ppf () = Format.fprintf ppf ";@ " in
  Format.fprintf ppf "@[<hv 1>[%a]@]"
    (Format.pp_print_list ~pp_sep pp_item)
    nest

let line =
  let units =
    Gen.list ~size:(Gen.int_range 0 2) (Gen.int_range 0 (count - 1))
  in
  Gen.map (fun (r, w) -> Line (r, w)) (Gen.pair units units)

let rec nest depth =
  let inner make = Gen.map make (nest (depth - 1)) in
  let items =
    if depth = 0 then [ (1, line) ]
    else
      [
        (4, line);
        (1, inner (fun nest -> Loop nest));
        (1, inner (fun nest -> Branch nest));
      ]
  in
  Gen.list ~size:(Gen.int_range 0 5) (Gen.frequency items)

let nests = Gen.with_pp pp_nest (nest 3)

(* The instructions of a nest, with the units that each reads and writes. The
   line that opens a loop and the one that ends it name some too. *)
let listed nest =
  let instr srcs = Ops.v Op.Noop ~src:srcs in
  let ids = ref 0 in
  let rec item = function
    | Line (reads, writes) -> [ (instr [], reads, writes) ]
    | Loop nest ->
        incr ids;
        around (Ops.range (Int 2) [ !ids ]) nest
    | Branch nest ->
        incr ids;
        let place = Ops.v Op.Noop ~src:[ Ops.range (Int 2) [ !ids ] ] in
        around (Ops.v Op.If ~src:[ place ]) nest
  and around first nest =
    let names = function Line (r, w) :: _ -> (r, w) | _ -> ([], []) in
    let r, w = names nest and r', w' = names (List.rev nest) in
    ((first, r, w) :: List.concat_map item nest) @ [ (instr [ first ], r', w') ]
  in
  Array.of_list (List.concat_map item nest)

let lines_of nest =
  let listed = listed nest in
  let loops = Lives.loops (Array.map (fun (u, _, _) -> u) listed) in
  Array.map2
    (fun (_, reads, writes) (loop, opens) ->
      { Lives.reads; writes; loop; opens })
    listed loops

(* Where a path goes from line [i]: on, or past the branch it opens, or back
   into the loop it ends. *)
let next (lines : Lives.line array) i =
  let past =
    match lines.(i).opens with
    | Some l when l.is_branch -> [ l.last + 1 ]
    | _ -> []
  and again =
    match lines.(i).loop with
    | Some l when l.last = i && not l.is_branch -> [ l.first + 1 ]
    | _ -> []
  in
  ((i + 1) :: past) @ again

(* Whether a path from line [i] through lines that [is_in] reads the unit [id]
   before it writes it. *)
let is_live (lines : Lives.line array) ~is_in id i =
  let met = Array.make (Array.length lines) false in
  let rec from i =
    i < Array.length lines
    && is_in i
    && (not met.(i))
    && begin
      met.(i) <- true;
      List.mem id lines.(i).reads
      || (not (List.mem id lines.(i).writes))
         && List.exists from (next lines i)
    end
  in
  from i

let ids = List.init count Fun.id
let has is_one nest = Array.exists is_one (lines_of nest)

let covers nest =
  let is_loop (l : Lives.line) =
    match l.opens with Some l -> not l.is_branch | None -> false
  and is_branch (l : Lives.line) =
    match l.opens with Some l -> l.is_branch | None -> false
  in
  cover "a loop" (has is_loop nest);
  cover "a branch" (has is_branch nest)

(* The loop around each line and the one it opens, by the nest itself. *)
let rec loops_of outer first = function
  | [] -> []
  | Line _ :: nest -> (outer, None) :: loops_of outer (first + 1) nest
  | ((Loop body | Branch body) as item) :: nest ->
      let rec length = function
        | Line _ -> 1
        | Loop body | Branch body ->
            2 + List.fold_left (fun n i -> n + length i) 0 body
      in
      let last = first + length item - 1 in
      let is_branch = match item with Branch _ -> true | _ -> false in
      let loop = Some { Lives.first; last; outer; is_branch } in
      ((outer, loop) :: loops_of loop (first + 1) body)
      @ ((loop, None) :: loops_of outer (last + 1) nest)

(* A loop and those around it: the lines of each, and whether it is a branch. *)
let rec chain = function
  | Some { Lives.first; last; outer; is_branch } ->
      ((first, last), is_branch) :: chain outer
  | None -> []

let loops = Testable.(list (pair (pair int int) bool))

let laws =
  [
    prop "a loop is from the line that opens it to the last that reads it" nests
      (fun nest ->
        covers nest;
        let nodes = Array.map (fun (u, _, _) -> u) (listed nest) in
        let found = Array.to_list (Lives.loops nodes) in
        let chains (loop, opens) = (chain loop, chain opens) in
        equal
          (list (pair loops loops))
          (List.map chains (loops_of None 0 nest))
          (List.map chains found));
    prop "a unit is live where a path reads it before it writes it" nests
      (fun nest ->
        covers nest;
        let lines = lines_of nest in
        let n = Array.length lines in
        let lives = Lives.find lines count in
        let found id =
          let is_in i (first, last) = first <= i && i <= last in
          let is_live i = List.exists (is_in i) lives.spans.(id) in
          List.filter is_live (List.init n Fun.id)
        in
        let expected id =
          let is_live = is_live lines ~is_in:(Fun.const true) id in
          List.filter is_live (List.init n Fun.id)
        in
        equal (list (list int)) (List.map expected ids) (List.map found ids);
        let enters id = List.mem 0 (expected id) in
        equal (list int) (List.filter enters ids) lives.entering);
    prop "a loop reads first what a path through a trip does" nests (fun nest ->
        covers nest;
        let lines = lines_of nest in
        let lives = Lives.find lines count in
        let expected (l : Lives.line) =
          match l.opens with
          | Some { first; last; is_branch = false; _ } ->
              let is_in i = first < i && i <= last in
              let is_first id = is_live lines ~is_in id (first + 1) in
              Some (last, List.filter is_first ids)
          | _ -> None
        in
        let found (last, _) = (last, lives.read_first.(last)) in
        let expected = List.filter_map expected (Array.to_list lines) in
        equal (list (pair int (list int))) expected (List.map found expected));
  ]

let () = exit @@ run "Lives" laws
