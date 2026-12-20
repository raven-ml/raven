(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'use touched = {
  reads : (int * 'use) list;
  writes : (int * 'use) list;
  closes : bool;
}

type dependence = Read_after_write | Write_after_read | Write_after_write
type need = Cycles of int | Finished of int
type wait = { cycles : int; written : int list; read : int list }

(* A use of a unit by the line [line], which started at the cycle [start]. *)
type 'use earlier = { line : int; start : int; use : 'use }

(* One pass. Each unit holds its earlier writes and reads that a later line may
   still have to wait for. A write leaves the earlier ones where they are: it
   may not happen, where its line is guarded, and the line that reads the unit
   is then due after them. *)
let settle (type use) ~(touches : _ -> use touched) ~need lines =
  let writes : (int, use earlier list) Hashtbl.t = Hashtbl.create 64 in
  let reads : (int, use earlier list) Hashtbl.t = Hashtbl.create 64 in
  (* The lines known to have written, and to have read. *)
  let written_lines = Hashtbl.create 64 and read_lines = Hashtbl.create 64 in
  let is_done dependence line =
    Hashtbl.mem written_lines line
    || (dependence = Write_after_read && Hashtbl.mem read_lines line)
  in
  let earlier held unit =
    Option.value (Hashtbl.find_opt held unit) ~default:[]
  in
  let settle_line (now, line) v =
    let touched = touches v in
    let cycle = ref (now + 1) and written = ref [] and read = ref [] in
    let wait_for dependence later e =
      match need dependence e.use later with
      | Cycles n -> cycle := max !cycle (e.start + n)
      | Finished n ->
          cycle := max !cycle (e.start + n);
          if not (is_done dependence e.line) then begin
            let known, waited =
              if dependence = Write_after_read then (read_lines, read)
              else (written_lines, written)
            in
            Hashtbl.add known e.line ();
            waited := e.line :: !waited
          end
    in
    let depend dependence held (unit, use) =
      List.iter (wait_for dependence (Some use)) (earlier held unit)
    in
    let close dependence held =
      Hashtbl.iter (fun _ es -> List.iter (wait_for dependence None) es) held
    in
    List.iter (depend Read_after_write writes) touched.reads;
    List.iter (depend Write_after_write writes) touched.writes;
    List.iter (depend Write_after_read reads) touched.writes;
    if touched.closes then begin
      close Read_after_write writes;
      close Write_after_write writes;
      close Write_after_read reads
    end;
    let start = !cycle in
    let written = List.sort compare !written in
    let read = List.sort compare !read in
    (* What no later line can have to wait for is dropped. *)
    let pending dependences e =
      List.exists
        (fun d ->
          let is_due n = e.start + n > start + 1 in
          match need d e.use None with
          | Cycles n -> is_due n
          | Finished n -> is_due n || not (is_done d e.line))
        dependences
    in
    let add held dependences (unit, use) =
      let es = List.filter (pending dependences) (earlier held unit) in
      Hashtbl.replace held unit ({ line; start; use } :: es)
    in
    if touched.closes then begin
      Hashtbl.reset writes;
      Hashtbl.reset reads
    end;
    List.iter
      (add writes [ Read_after_write; Write_after_write ])
      touched.writes;
    List.iter (add reads [ Write_after_read ]) touched.reads;
    ((start, line + 1), (v, { cycles = start - now; written; read }))
  in
  snd (List.fold_left_map settle_line (0, 0) lines)
