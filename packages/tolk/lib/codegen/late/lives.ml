(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

(* Loops *)

type loop = { first : int; last : int; outer : loop option; is_branch : bool }

let opens_loop u = is Op.Range u || is Op.If u
let is_branch u = is Op.If u || Isa.is_branch u

let loops nodes =
  let n = Array.length nodes in
  let opened = Tbl.create 8 in
  let last = Array.make n (-1) in
  let read i s =
    if opens_loop s then
      Option.iter (fun first -> last.(first) <- i) (Tbl.find_opt opened s)
  in
  Array.iteri
    (fun i u ->
      if opens_loop u then Tbl.replace opened u i
      else if not (Isa.is_label u) then List.iter (read i) (src u))
    nodes;
  let current = ref None in
  Helpers.init_array n ~fill:(None, None) (fun first ->
      let u = nodes.(first) in
      let outer = !current in
      (match outer with
      | Some l when l.last = first -> current := l.outer
      | _ -> ());
      if last.(first) < 0 then (outer, None)
      else begin
        let last = last.(first) and is_branch = is_branch u in
        current := Some { first; last; outer; is_branch };
        (outer, !current)
      end)

let ends i = function Some loop -> loop.last = i | None -> false

(* Units *)

let named_units make defined =
  let named = Tbl.create (Array.length defined) in
  let parts r = List.init (Isa.units r) (Isa.part r) in
  let found name = Option.value (Tbl.find_opt named name) ~default:[] in
  let state i name choices =
    if not (Tbl.mem named name) then Tbl.replace named name (make i choices)
  in
  let define i { Isa.name; choices } =
    match Isa.part_of name with
    | Some (whole, _, _) -> state i whole choices
    | None when Isa.is_physical name ->
        List.iter (fun p -> state i p [ p ]) (parts name)
    | None -> state i name choices
  in
  Array.iteri (fun i -> List.iter (define i)) defined;
  fun name ->
    match Tbl.find_opt named name with
    | Some units -> units
    | None -> (
        match Isa.part_of name with
        | Some (whole, first, k) -> List.take k (List.drop first (found whole))
        | None when Isa.is_physical name -> List.concat_map found (parts name)
        | None -> [])

(* Lives *)

type line = {
  reads : int list;
  writes : int list;
  loop : loop option;
  opens : loop option;
}

type t = {
  reads : int list array;
  writes : int list array;
  spans : (int * int) list array;
  read_first : int list array;
  entering : int list;
}

(* The line [i] comes before those that [found] has for the unit [id]. *)
let note found i id =
  match found.(id) with
  | i' :: _ when i' = i -> ()
  | is -> found.(id) <- i :: is

let lines_of count lines units =
  let found = Array.make count [] in
  for i = Array.length lines - 1 downto 0 do
    List.iter (note found i) (units i lines.(i))
  done;
  found

module Units = Set.Make (Int)

(* The units each loop reads before it writes them, by its last line. *)
let read_first (lines : line array) =
  let found = Array.make (Array.length lines) [] in
  (* What is live, by the loop whose lines read it: the innermost first, each
     with whether it is a branch. What no loop reads is left out. A write in a
     loop, which runs, is one for the loops around it. *)
  let rec write id = function
    | [] -> []
    | (is_branch, live) :: around ->
        let around = if is_branch then around else write id around in
        (is_branch, Units.remove id live) :: around
  in
  let read id = function
    | [] -> []
    | (is_branch, live) :: around -> (is_branch, Units.add id live) :: around
  in
  let leave loop live around =
    if not loop.is_branch then found.(loop.last) <- Units.elements live;
    match around with
    | [] -> []
    | (is_branch, outer) :: around ->
        (is_branch, Units.union live outer) :: around
  in
  let step i (l : line) live =
    let live =
      match l.loop with
      | Some loop when loop.last = i -> (loop.is_branch, Units.empty) :: live
      | _ -> live
    in
    let live =
      match (l.opens, live) with
      | Some loop, (_, own) :: around -> leave loop own around
      | _ -> live
    in
    List.fold_right read l.reads (List.fold_right write l.writes live)
  in
  let live = ref [] in
  for i = Array.length lines - 1 downto 0 do
    live := step i lines.(i) !live
  done;
  found

let find (lines : line array) count =
  let n = Array.length lines and read_first = read_first lines in
  let reads = Array.make count [] and writes = Array.make count [] in
  (* The end of the span being found of each unit, or -1. *)
  let spans = Array.make count [] and until = Array.make count (-1) in
  (* What is live after each branch and written in it, which its If is reached
     with. *)
  let over = Array.make n [] in
  let reach i id = if until.(id) < 0 then until.(id) <- i in
  let rec leave last id = function
    | Some loop when loop.last < last ->
        if loop.is_branch then over.(loop.last) <- id :: over.(loop.last);
        leave last id loop.outer
    | _ -> ()
  in
  let start first id =
    let last = until.(id) in
    until.(id) <- -1;
    if last >= first then
      match spans.(id) with
      | (next, last') :: rest when next <= last + 1 ->
          spans.(id) <- (first, last') :: rest
      | later -> spans.(id) <- (first, last) :: later
  in
  let define i loop id =
    let last = until.(id) in
    if last >= 0 then begin
      start (i + 1) id;
      leave last id loop
    end
  in
  for i = n - 1 downto 0 do
    let l = lines.(i) in
    if ends i l.loop then List.iter (reach i) read_first.(i);
    Option.iter (fun loop -> List.iter (reach i) over.(loop.last)) l.opens;
    List.iter (define i l.loop) l.writes;
    List.iter (reach i) l.reads;
    List.iter (note writes i) l.writes;
    List.iter (note reads i) l.reads
  done;
  let entering = ref [] in
  for id = count - 1 downto 0 do
    if until.(id) >= 0 then begin
      entering := id :: !entering;
      start 0 id
    end
  done;
  { reads; writes; spans; read_first; entering = !entering }
