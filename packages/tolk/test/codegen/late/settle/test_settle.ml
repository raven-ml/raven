(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Settle, over drawn lists of a machine whose times are drawn too, against the
   checker of what a settled kernel must keep (Timing). *)

open Windtrap
open Tolk

(* A machine of three uses. [needs] is what each pair of them needs, by the
   dependence. One that is not timed is to be done too, by a counter that is up
   [raised] cycles after its line starts. *)
let uses = 3
let raised = 2

let dependences =
  [ Settle.Read_after_write; Write_after_read; Write_after_write ]

type machine = { timed : bool list; cycles : int list }

let need { timed; cycles } dependence earlier later =
  let rec place d = function
    | [] -> assert false
    | d' :: ds -> if d = d' then 0 else 1 + place d ds
  in
  let pair later =
    let table = (place dependence dependences * uses) + earlier in
    List.nth cycles ((table * uses) + later)
  in
  let cycles =
    match later with
    | Some later -> pair later
    | None -> List.fold_left max 0 (List.init uses pair)
  in
  if List.nth timed earlier then Settle.Cycles cycles
  else Finished (max raised cycles)

let machine =
  let open Gen in
  let pairs = List.length dependences * uses * uses in
  map
    (fun (timed, cycles) -> { timed; cycles })
    (pair
       (list ~size:(constant uses) bool)
       (list ~size:(constant pairs) (int_range 1 9)))

(* Lines that share three units, each of one use. One that closes touches none
   and jumps to any other, and the line after it may run too. *)
type line = { touched : int Settle.touched; target : int }

let line ~may_close =
  let open Gen in
  let units = list ~size:(int_range 0 2) (int_range 0 2) in
  let touching (use, reads, writes) =
    let used = List.map (fun unit -> (unit, use)) in
    let touched =
      { Settle.reads = used reads; writes = used writes; closes = false }
    in
    { touched; target = 0 }
  in
  let closing target =
    { touched = { Settle.reads = []; writes = []; closes = true }; target }
  in
  let touching = map touching (triple (int_range 0 (uses - 1)) units units) in
  if not may_close then touching
  else frequency [ (4, touching); (1, map closing (int_range 0 1000)) ]

let pp ppf (m, lines) =
  let units ppf l =
    List.iter (fun (unit, use) -> Format.fprintf ppf " %d:%d" unit use) l
  in
  Format.fprintf ppf "timed %s, cycles %s@."
    (String.concat " " (List.map string_of_bool m.timed))
    (String.concat " " (List.map string_of_int m.cycles));
  List.iter
    (fun { touched = { Settle.reads; writes; closes }; target } ->
      Format.fprintf ppf "reads%a writes%a%s@." units reads units writes
        (if closes then Printf.sprintf " to %d" target else ""))
    lines

let drawn ~may_close size =
  Gen.with_pp pp
    (Gen.pair machine (Gen.list ~size:(Gen.int_range 1 size) (line ~may_close)))

(* Each line raises two counters of its own: until it has written, and until it
   has read. *)
let read_counter line = (2 * line) + 1

let check m waited =
  let count = List.length waited in
  let cycles = List.map (fun (_, w) -> w.Settle.cycles) waited @ [ 1 ] in
  let word at ({ touched; target }, (w : Settle.wait)) =
    let after = if at + 1 < count then [ at + 1 ] else [] in
    {
      Timing.text = "";
      touched;
      least = 1;
      cycles = List.nth cycles (at + 1);
      waits = List.map (( * ) 2) w.written @ List.map read_counter w.read;
      written = Some (2 * at);
      read = Some (read_counter at);
      next = (if touched.closes then (target mod count) :: after else after);
    }
  in
  Timing.check ~raised ~need:(need m) (Array.of_list (List.mapi word waited))

let settle m lines =
  Settle.settle ~touches:(fun l -> l.touched) ~need:(need m) lines

(* The lists of waits that lack one line to wait for, or one cycle. *)
let cut waited =
  let shorter (w : Settle.wait) =
    let without n = { w with written = List.filter (( <> ) n) w.written } in
    let unread n = { w with read = List.filter (( <> ) n) w.read } in
    let fewer =
      if w.cycles > 1 then [ { w with cycles = w.cycles - 1 } ] else []
    in
    fewer @ List.map without w.written @ List.map unread w.read
  in
  List.concat
    (List.mapi
       (fun k (line, w) ->
         List.map
           (fun w ->
             List.mapi (fun j x -> if j = k then (line, w) else x) waited)
           (shorter w))
       waited)

let laws =
  [
    prop "every path gives two lines what they need of each other"
      (drawn ~may_close:true 12) (fun (m, lines) ->
        let closes = List.exists (fun l -> l.touched.Settle.closes) lines in
        cover "a jump" closes;
        check m (settle m lines));
    prop "no wait of a list without jumps could be shorter"
      (drawn ~may_close:false 8) (fun (m, lines) ->
        let waited = settle m lines in
        let cuts = cut waited in
        cover "a wait" (cuts <> []);
        List.iter
          (fun cut ->
            match check m cut with
            | () -> fail "a shorter wait passes as well"
            | exception Timing.Broken _ -> ())
          cuts);
    prop "lines keep their order" (drawn ~may_close:true 12) (fun (m, lines) ->
        equal bool true
          (List.for_all2 ( == ) lines (List.map fst (settle m lines))));
  ]

let () = exit @@ run "Settle" laws
