(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

(* A cell the runner ran, with the values of inputs it ran with. [ended] is
   [None] while it runs. [off] says why its outputs are off the file: each cell
   at or above it, in the runs that built its checkpoint, that was stopped or
   read an input away from its default. *)
type link = {
  request : Quill_protocol.cell;
  values : (string * string) list;
  outputs : Quill_protocol.output list;
  inputs : Quill_protocol.input list;
  ended : (Quill_protocol.ended, string) result option;
  stopped : bool;
  off : string list;
}

type ask = From of int | Fresh

(* [links] are the cells the runner ran, from the first; while [child] lives,
   its checkpoints are theirs. After the runner died they stay, to be shown,
   until the next run. [ran] is the requests of the notebook the links ran from,
   which places them in a notebook changed since: the links agree with its first
   cells. [working] holds while the thread runs what was asked, and [in_cell]
   while a cell runs. *)
type t = {
  runner : string list -> (string, string) result;
  lock : Mutex.t;
  changed : Condition.t;
  mutable generation : int;
  mutable doc : Quill_doc.t;
  mutable values : (string * string) list; (* Of inputs, by label. *)
  mutable child : Child.t option;
  mutable links : link list;
  mutable ran : Quill_protocol.cell list;
  mutable asked : ask option;
  mutable working : bool;
  mutable in_cell : int option;
  mutable stopping : bool;
  mutable late_stop : bool;
      (* A Stop reached the runner after its cell ended: the next run unstops it
         first. *)
  mutable status : string;
  mutable note : string; (* Why the run started where it did, if it moved. *)
  mutable closed : bool;
  mutable thread : Thread.t option;
  mutable awaiting : Unix.file_descr list;
      (* The pipes each {!await} blocks on, written at each change. *)
}

let locked t f = Mutex.protect t.lock f

(* [notify fd] writes to a pipe that is non-blocking: a full pipe already wakes
   its reader. *)
let notify fd =
  try ignore (Unix.single_write_substring fd "x" 0 1)
  with Unix.Unix_error ((EAGAIN | EWOULDBLOCK), _, _) -> ()

(* Call with the lock held. *)
let changed t =
  t.generation <- t.generation + 1;
  Condition.broadcast t.changed;
  List.iter notify t.awaiting

let requests doc =
  List.mapi (fun i -> Notebook.request (i + 1)) (Quill_doc.cells doc)

(* What a session shows *)

type view = {
  doc : Quill_doc.t;
  cells :
    (Quill_doc.region * Quill_html.mark option * Quill_protocol.input list) list;
  values : (string * string) list;
  figures : (string * string) list;
  busy : bool;
  status : string;
}

let unended = Ok { Quill_protocol.error = None; stopped = false }

(* [as_text i v] is the value [v] of the input [i] as the page says it. *)
let as_text (i : Quill_protocol.input) v =
  match i.control with Choice _ | Text -> strf "%S" v | _ -> v

(* [unset values l] says that a value was set, since [l] ran, for an input it
   read, if one was. *)
let unset values (l : link) =
  List.find_map
    (fun (i : Quill_protocol.input) ->
      match List.assoc_opt i.label values with
      | Some v when List.assoc_opt i.label l.values <> Some v ->
          Some (strf "%s was set to %s" i.label (as_text i v))
      | _ -> None)
    l.inputs

(* [shown doc c l ~stale] is what cell [c] shows of [l], its mark, the figures
   it drew, and whether the cells below it are blocked. [stale] says why a cell
   at or above [l] is stale, if one is. *)
let shown doc c l ~stale =
  let j =
    Notebook.judge doc c l.outputs (Option.value ~default:unended l.ended)
  in
  match (l.ended, stale) with
  | None, _ ->
      ({ j.region with error = None }, Some Quill_html.Running, j.figures, false)
  | Some _, Some why ->
      ( j.region,
        Some (Quill_html.Stale why),
        j.figures,
        Option.is_some j.failure && not l.stopped )
  | Some _, None ->
      let mark =
        if l.off = [] then None
        else Some (Quill_html.Off_file (String.concat "; " l.off))
      in
      (j.region, mark, j.figures, Option.is_some j.failure && not l.stopped)

(* [moves a b] maps each position in [a], from 0, to its place in [b], when it
   has one: the cells of [a] and [b] that a longest common subsequence pairs, by
   source and [.fails], and inside each hunk between them of as many cells on
   both sides, the cells in turn. Other cells of [a] are gone. *)
let moves (a : Quill_protocol.cell list) (b : Quill_protocol.cell list) =
  let a = Array.of_list a and b = Array.of_list b in
  let n = Array.length a and m = Array.length b in
  let same i j = a.(i).source = b.(j).source && a.(i).fails = b.(j).fails in
  let moved = Array.make n None in
  (* The cells both begin and end with pair as they are, and the table spans the
     cells between: [lcs.(i).(j)] is the length of a longest common subsequence
     of the cells of [a] from [p + i] and of [b] from [p + j]. *)
  let p = ref 0 in
  while !p < min n m && same !p !p do
    moved.(!p) <- Some !p;
    incr p
  done;
  let p = !p and q = ref 0 in
  while p + !q < min n m && same (n - 1 - !q) (m - 1 - !q) do
    moved.(n - 1 - !q) <- Some (m - 1 - !q);
    incr q
  done;
  let n' = n - p - !q and m' = m - p - !q in
  let lcs = Array.make_matrix (n' + 1) (m' + 1) 0 in
  for i = n' - 1 downto 0 do
    for j = m' - 1 downto 0 do
      lcs.(i).(j) <-
        (if same (p + i) (p + j) then lcs.(i + 1).(j + 1) + 1
         else max lcs.(i + 1).(j) lcs.(i).(j + 1))
    done
  done;
  let hunk i0 i j0 j =
    if i - i0 = j - j0 then
      for k = 0 to i - i0 - 1 do
        moved.(p + i0 + k) <- Some (p + j0 + k)
      done
  in
  let rec walk i0 j0 i j =
    if i = n' || j = m' then hunk i0 n' j0 m'
    else if same (p + i) (p + j) then begin
      hunk i0 i j0 j;
      moved.(p + i) <- Some (p + j);
      walk (i + 1) (j + 1) (i + 1) (j + 1)
    end
    else if lcs.(i + 1).(j) >= lcs.(i).(j + 1) then walk i0 j0 (i + 1) j
    else walk i0 j0 i (j + 1)
  in
  walk 0 0 0 0;
  moved

let view_cells (t : t) =
  let doc = t.doc in
  let from_file blocked (c : Quill_doc.cell) =
    let mark =
      match blocked with
      | Some f -> Some (Quill_html.Blocked (strf "cell %d failed" f))
      | None -> if Quill_doc.stale doc then Some (Quill_html.Stale "") else None
    in
    (c.region, mark, [])
  in
  (* Below the first changed cell, a link shows its outputs where its cell now
     is, running or stale, so that a change never hides a running cell. *)
  let changed k figures out links =
    let cells = Array.of_list (Quill_doc.cells doc) in
    let moved = moves t.ran (requests doc) in
    let why = strf "the notebook changed at cell %d since it ran" (k + 1) in
    let place l (d, figures) =
      match if k + d < Array.length moved then moved.(k + d) else None with
      | Some j when j < Array.length cells ->
          let region, mark, drawn, _ =
            shown doc cells.(j) l ~stale:(Some why)
          in
          out.(j) <- (region, mark, l.inputs);
          (d + 1, drawn @ figures)
      | _ -> (d + 1, figures)
    in
    let _, figures = List.fold_left (Fun.flip place) (0, figures) links in
    (Array.to_list out, figures)
  in
  (* A value set for an input a cell read, which no run read since, makes the
     cell and the cells below it stale. *)
  let rec walk i blocked stale acc figures cells links =
    match (cells, links) with
    | c :: cells, l :: links when l.request = Notebook.request i c ->
        let stale =
          match stale with Some _ -> stale | None -> unset t.values l
        in
        let region, mark, drawn, blocks = shown doc c l ~stale in
        walk (i + 1)
          (if blocks then Some i else None)
          stale
          ((region, mark, l.inputs) :: acc)
          (drawn @ figures) cells links
    | cells, links ->
        let out =
          Array.of_list
            (List.rev_append acc (List.map (from_file blocked) cells))
        in
        changed (i - 1) figures out links
  in
  walk 1 None None [] [] (Quill_doc.cells doc) t.links

let view (t : t) =
  locked t @@ fun () ->
  let cells, figures = view_cells t in
  let status =
    match t.in_cell with
    | Some i when t.stopping ->
        strf
          "Stopping cell %d: it stops once its OCaml code runs. Stop again \
           kills the runner."
          i
    | Some i -> strf "Running cell %d of %d.%s" i (List.length cells) t.note
    | None -> t.status ^ t.note
  in
  {
    doc = t.doc;
    cells;
    values = t.values;
    figures;
    busy = t.working || Option.is_some t.asked;
    status;
  }

(* Asking *)

(* Call with the lock held. *)
let ask t a =
  t.asked <-
    (match (t.asked, a) with
    | Some Fresh, _ | _, Fresh -> Some Fresh
    | Some (From j), From k -> Some (From (min j k))
    | None, a -> Some a);
  changed t

let run t k = locked t (fun () -> ask t (From k))

let fresh t =
  locked t @@ fun () ->
  ask t Fresh;
  if t.working then Option.iter Child.abort t.child

let stop t =
  locked t @@ fun () ->
  t.asked <- None;
  if t.working then
    begin match t.in_cell with
    | Some _ when t.stopping -> Option.iter Child.abort t.child
    | Some _ ->
        t.stopping <- true;
        Option.iter Child.interrupt t.child
    | None -> t.stopping <- true
    end;
  changed t

(* [first_difference a b] is the first position, from 1, at which [a] and [b]
   differ, if they do. *)
let first_difference a b =
  let rec go i a b =
    match (a, b) with
    | [], [] -> None
    | x :: a, y :: b when x = y -> go (i + 1) a b
    | _ -> Some i
  in
  go 1 a b

let edit t doc =
  locked t @@ fun () ->
  let before = requests t.doc and now = requests doc in
  t.doc <- doc;
  (match first_difference before now with
  | Some d when Option.is_some t.child && t.links <> [] && d <= List.length now
    ->
      ask t (From d)
  | _ -> ());
  changed t

let write ?run t doc =
  locked t @@ fun () ->
  t.doc <- doc;
  Option.iter (fun k -> ask t (From k)) run;
  changed t

(* [reads label l] holds when [l] read the input [label]. *)
let reads label l =
  List.exists (fun (i : Quill_protocol.input) -> i.label = label) l.inputs

let set t label value =
  locked t @@ fun () ->
  if List.assoc_opt label t.values <> Some value then begin
    t.values <- (label, value) :: List.remove_assoc label t.values;
    Option.iter
      (fun i -> ask t (From (i + 1)))
      (List.find_index (reads label) t.links);
    changed t
  end

let unreadable t report =
  locked t @@ fun () ->
  t.status <- report;
  changed t

(* Running *)

(* [moved_note kept moved] says why a run starts at cell [kept + 1]. *)
let moved_note kept (moved : Quill_protocol.moved option) =
  let from = strf " From cell %d:" (kept + 1) in
  match moved with
  | None -> ""
  | Some (Changed { name; by = Some c; _ }) ->
      strf "%s `%s` was changed by the last run of cell %d." from name c
  | Some (Changed { name; bound; by = None }) ->
      strf "%s `%s`, which cell %d made, changed." from name bound
  | Some (Unobservable { name; bound }) ->
      strf "%s `%s`, which cell %d made, holds state quill cannot read." from
        name bound
  | Some (Retyped { name; bound }) ->
      strf "%s a later cell fixed the type of `%s`, which cell %d made." from
        name bound

let set_status t s =
  locked t @@ fun () ->
  t.status <- s;
  changed t

let set_note t s =
  locked t @@ fun () ->
  t.note <- s;
  changed t

let take n l = List.filteri (fun i _ -> i < n) l

(* [replace t doc ~libraries why] replaces the runner with a fresh one. *)
let replace t doc ~libraries why =
  let old =
    locked t @@ fun () ->
    let old = t.child in
    t.child <- None;
    t.late_stop <- false;
    t.links <- [];
    t.ran <- requests doc;
    changed t;
    old
  in
  Option.iter Child.kill old;
  let started =
    Result.bind (t.runner libraries) (fun runner ->
        Notebook.spawn ~runner ~libraries doc)
  in
  match started with
  | Error e ->
      set_status t e;
      false
  | Ok child ->
      locked t (fun () ->
          t.child <- Some child;
          t.note <- why;
          changed t);
      true

(* [prepare t doc ~libraries ask] readies the runner for [ask]: a fresh one, or
   the one there, gone back to the restore point. It is [false] when nothing can
   run. *)
let prepare t doc ~libraries ask =
  let reusable =
    match (ask, t.child) with
    | From k, Some child when Child.libraries child = libraries ->
        Some (k, child)
    | _ -> None
  in
  match reusable with
  | None -> replace t doc ~libraries ""
  | Some (k, child) -> (
      let ran = List.length t.links in
      let from =
        match
          first_difference
            (take ran (requests doc))
            (List.map (fun l -> l.request) t.links)
        with
        | Some d -> min k d
        | None -> k
      in
      (* A run starts at the latest at the first stale cell. *)
      let stale =
        locked t @@ fun () ->
        List.find_index (fun l -> Option.is_some (unset t.values l)) t.links
      in
      let from =
        Option.fold ~none:from ~some:(fun j -> min from (j + 1)) stale
      in
      if from > ran then true
      else
        let sources =
          List.map (fun (c : Quill_doc.cell) -> c.source) (Quill_doc.cells doc)
        in
        match Child.restore child ~cell:from ~cells:sources with
        | Ok (Restored { kept; moved }) ->
            locked t (fun () ->
                t.links <- take kept t.links;
                t.ran <- requests doc;
                t.note <- moved_note kept moved;
                changed t);
            true
        | Ok (Replace why) ->
            replace t doc ~libraries (strf " In a fresh runner: %s." why)
        | Ok _ -> false
        | Error e ->
            Child.kill child;
            locked t (fun () ->
                t.child <- None;
                t.status <- e;
                changed t);
            false)

let blocks doc c l =
  match l.ended with
  | None -> false
  | Some ended ->
      Option.is_some (Notebook.judge doc c l.outputs ended).failure
      && not l.stopped

let set_last t l = t.links <- take (List.length t.links - 1) t.links @ [ l ]

(* [away i] says that the cell read the input [i] away from its default, if it
   did. *)
let away (i : Quill_protocol.input) =
  if i.value = i.default then None
  else
    Some
      (strf "%s = %s here; the file has %s" i.label (as_text i i.value)
         (as_text i i.default))

let before_cell = ref ignore
let after_cell = ref ignore

(* [run_cells t doc child] runs the cells below the runner's links, one by one,
   until one fails or stops, or something else is asked for. *)
let rec run_cells t doc child =
  let cells = Quill_doc.cells doc in
  let i = List.length t.links + 1 in
  let last = match List.rev t.links with l :: _ -> Some l | [] -> None in
  let blocked =
    match last with
    | Some l -> blocks doc (List.nth cells (i - 2)) l
    | None -> false
  in
  if blocked then set_status t (strf "Cell %d failed." (i - 1))
  else if i > List.length cells then set_status t "Ran every cell."
  else begin
    let c = List.nth cells (i - 1) in
    let off = match last with Some l -> l.off | None -> [] in
    let link =
      {
        request = Notebook.request i c;
        values = [];
        outputs = [];
        inputs = [];
        ended = None;
        stopped = false;
        off;
      }
    in
    !before_cell ();
    (* A Stop either lands before this, and the cell does not start, or finds
       the cell in [in_cell] and interrupts it. *)
    let next =
      locked t @@ fun () ->
      if t.stopping || t.closed then `Stopped
      else if Option.is_some t.asked then `Asked
      else
        match
          first_difference (take i (requests doc)) (take i (requests t.doc))
        with
        | Some d -> `Changed d
        | None -> begin
            let link = { link with values = t.values } in
            t.links <- t.links @ [ link ];
            t.ran <- requests doc;
            t.in_cell <- Some i;
            changed t;
            let unstop = t.late_stop in
            t.late_stop <- false;
            `Run (unstop, link)
          end
    in
    match next with
    | `Stopped -> set_status t (strf "Stopped before cell %d." i)
    | `Asked -> ()
    | `Changed d ->
        set_status t (strf "Cell %d changed: Shift-Enter runs from it." d)
    | `Run (unstop, link) -> run_link t doc child i link ~unstop
  end

and run_link t doc child i link ~unstop =
  let values = link.values in
  let progress (shown : Child.shown) =
    locked t (fun () ->
        set_last t { link with outputs = shown.outputs; inputs = shown.inputs };
        changed t)
  in
  let shown, ended = Child.run ~progress ~unstop ~values child link.request in
  !after_cell ();
  let continue =
    locked t @@ fun () ->
    let stopped =
      match ended with Ok e -> e.stopped | Error _ -> t.stopping
    in
    (* The Stop was sent while the cell ran, and the runner took it after. *)
    if t.stopping && not stopped then t.late_stop <- true;
    let off =
      List.fold_left
        (fun off why -> if List.mem why off then off else off @ [ why ])
        link.off
        ((if stopped then [ strf "cell %d was stopped" i ] else [])
        @ List.filter_map away shown.inputs)
    in
    (* A value set while the cell ran, before it read it, runs it again, unless
       a Stop cancelled the runs asked for. *)
    let set_since (input : Quill_protocol.input) =
      List.assoc_opt input.label values <> List.assoc_opt input.label t.values
    in
    if (not t.stopping) && List.exists set_since shown.inputs then
      ask t (From i);
    let outputs = shown.outputs and inputs = shown.inputs in
    set_last t { link with outputs; inputs; ended = Some ended; stopped; off };
    t.in_cell <- None;
    if stopped then t.status <- strf "Stopped cell %d." i;
    changed t;
    Result.is_ok ended && not stopped
  in
  match ended with
  | Error e ->
      Child.kill child;
      locked t (fun () ->
          t.child <- None;
          if not t.stopping then
            t.status <- strf "The runner died in cell %d: %s." i e;
          changed t)
  | Ok _ -> if continue then run_cells t doc child

let execute t ask =
  set_note t "";
  let doc = locked t (fun () -> t.doc) in
  match Declaration.libraries doc with
  | Error es ->
      set_status t
        (String.concat "\n"
           (List.map (Format.asprintf "%a" Quill_doc.pp_error) es))
  | Ok libraries -> (
      if prepare t doc ~libraries ask then
        match t.child with Some child -> run_cells t doc child | None -> ())

let rec work t =
  let asked =
    locked t @@ fun () ->
    while Option.is_none t.asked && not t.closed do
      Condition.wait t.changed t.lock
    done;
    let asked = t.asked in
    t.asked <- None;
    t.working <- Option.is_some asked && not t.closed;
    t.stopping <- false;
    changed t;
    if t.closed then None else asked
  in
  match asked with
  | None -> ()
  | Some a ->
      (try execute t a
       with exn -> set_status t ("quill failed: " ^ Printexc.to_string exn));
      locked t (fun () ->
          t.working <- false;
          t.in_cell <- None;
          t.stopping <- false;
          changed t);
      work t

let create ~runner doc =
  let t =
    {
      runner;
      lock = Mutex.create ();
      changed = Condition.create ();
      generation = 0;
      doc;
      values = [];
      child = None;
      links = [];
      ran = requests doc;
      asked = None;
      working = false;
      in_cell = None;
      stopping = false;
      late_stop = false;
      status = "Nothing has run.";
      note = "";
      closed = false;
      thread = None;
      awaiting = [];
    }
  in
  t.thread <- Some (Thread.create work t);
  t

(* A condition variable has no timeout, so [await] blocks in [select] on a pipe
   of its own, which each change writes. Every change moves the generation, so a
   readable pipe ends the wait. *)
let await ?(until = infinity) t g =
  let r, w = Unix.pipe ~cloexec:true () in
  let ready () = t.generation > g || t.closed in
  Fun.protect ~finally:(fun () ->
      locked t (fun () -> t.awaiting <- List.filter (( != ) w) t.awaiting);
      Unix.close r;
      Unix.close w)
  @@ fun () ->
  Unix.set_nonblock w;
  locked t (fun () -> t.awaiting <- w :: t.awaiting);
  let rec wait () =
    let left = until -. Unix.gettimeofday () in
    if left > 0. && not (locked t ready) then begin
      let timeout = if left = infinity then -1. else left in
      (try ignore (Unix.select [ r ] [] [] timeout)
       with Unix.Unix_error (EINTR, _, _) -> ());
      wait ()
    end
  in
  wait ();
  locked t (fun () -> if t.closed then None else Some t.generation)

let settle t =
  locked t @@ fun () ->
  while (t.working || Option.is_some t.asked) && not t.closed do
    Condition.wait t.changed t.lock
  done

let close t =
  locked t (fun () ->
      t.closed <- true;
      t.asked <- None;
      Option.iter Child.abort t.child;
      changed t);
  Option.iter Thread.join t.thread;
  Option.iter Child.kill t.child
