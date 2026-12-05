(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

(* A cell the runner ran, with the values of inputs it ran with. [ended] is
   [None] while it runs. [off] says why its outputs are off the file: each cell
   at or above it, in the runs that built its checkpoint, that was stopped or
   read an input away from its default. [took] is how long it ran, in seconds,
   once it ended. *)
type link = {
  request : Quill_protocol.cell;
  values : (string * string) list;
  outputs : Quill_protocol.output list;
  inputs : Quill_protocol.input list;
  ended : (Quill_protocol.ended, string) result option;
  stopped : bool;
  off : string list;
  took : float option;
}

(* A run from the restore point to the cell [upto], from 1, or a run of every
   cell in a new runner. [from] is the cell the restore point is at the latest
   above. *)
type ask = Run of { from : int; upto : int } | Fresh

(* The last cell of a run to the end. *)
let the_end = max_int

(* Links of earlier runs, each with its cell's index in [against], the requests
   of the notebook when they were kept, which places them in a notebook changed
   since. They show stale until their cells run again, because the cell [why]
   names, by its index in [against], did what it says: "changed". *)
type shelf = {
  against : Quill_protocol.cell list;
  kept : (int * link) list;
  why : int * string;
}

(* [links] are the cells the runner ran, from the first; while [child] lives,
   its checkpoints are theirs. After the runner died they stay, to be shown,
   until the next run. [ran] is the requests of the notebook the links ran from,
   which places them in a notebook changed since: the links agree with its first
   cells. [past] holds the links of earlier runs below them. [target] is the
   last cell, from 1, of the last run, in [doc]'s cells, or {!the_end}; [upto]
   is the last cell of the run in progress. [working] holds while the thread
   runs what was asked, and [in_cell] while a cell runs. *)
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
  mutable past : shelf;
  mutable target : int;
  mutable upto : int option;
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
      (* The pipes of the {!await}s that no change woke yet. *)
}

let locked t f = Mutex.protect t.lock f

(* [notify fd] writes the one byte that wakes an {!await}. Each pipe is written
   once, at the change that wakes it, so the write never fills it and never
   blocks. *)
let notify fd = ignore (Unix.single_write_substring fd "x" 0 1)

(* Call with the lock held. *)
let changed t =
  t.generation <- t.generation + 1;
  Condition.broadcast t.changed;
  List.iter notify t.awaiting;
  t.awaiting <- []

let requests doc =
  List.mapi (fun i -> Notebook.request doc (i + 1)) (Quill_doc.cells doc)

(* What a session shows *)

type cell = {
  region : Quill_doc.region;
  error_at : (int * int) option;
  mark : Quill_html.mark option;
  inputs : Quill_protocol.input list;
  took : float option;
}

type view = {
  doc : Quill_doc.t;
  cells : cell list;
  values : (string * string) list;
  figures : (string * string) list;
  busy : bool;
  status : string;
}

let unended = Ok { Quill_protocol.error = None; at = None; stopped = false }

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

(* [shown doc c l ~stale] is what cell [c] shows of [l], the figures it drew,
   and whether the cells below it are blocked. [stale] says why a cell at or
   above [l] is stale, if one is. A stopped cell shows what it printed, and its
   stop as its mark, not as an error. *)
let shown doc c l ~stale =
  let j =
    Notebook.judge doc c l.outputs (Option.value ~default:unended l.ended)
  in
  let region =
    if l.stopped || Option.is_none l.ended then { j.region with error = None }
    else j.region
  in
  let mark =
    match (l.ended, stale) with
    | None, _ -> Some Quill_html.Running
    | Some _, Some why -> Some (Quill_html.Stale why)
    | Some _, None when l.stopped -> Some Stopped
    | Some _, None when l.off = [] -> None
    | Some _, None -> Some (Off_file (String.concat "; " l.off))
  in
  let blocks =
    Option.is_some l.ended && Option.is_some j.failure && not l.stopped
  in
  (* The bytes an error names are those of the code that ran. *)
  let error_at =
    match l.ended with
    | Some (Ok e)
      when l.request.source = c.source && Option.is_some region.error ->
        e.at
    | _ -> None
  in
  ( { region; error_at; mark; inputs = l.inputs; took = l.took },
    j.figures,
    blocks )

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

(* [place ran links now] is each of [links], by its cell's index in [ran], by
   its cell's index in [now], where it has one. *)
let place ran links now =
  let moved = moves ran now in
  List.filter_map
    (fun (o, l) ->
      Option.map
        (fun j -> (j, l))
        (if o < Array.length moved then moved.(o) else None))
    links

(* [numbered l] is each element of [l] with its index. *)
let numbered l = List.mapi (fun i x -> (i, x)) l

(* A cell with outputs in the file. *)
let stores (c : Quill_doc.cell) =
  c.region.outputs <> [] || Option.is_some c.region.error

(* What each cell shows: the runner's links that agree with the cells from the
   first; below them, each other link, the runner's or a past one, where its
   cell now is, stale, so that a change never hides a running cell; and the
   file's regions elsewhere, stale when the stamp does not hold. Below a failure
   every cell is blocked, and the cells a run has yet to reach are queued. *)
let never_ran = "Nothing has run."

(* Before any run, the status says once why the file's outputs are stale, and a
   cell without outputs is unmarked. Once anything ran, such a cell is one no
   run reached, and is stale with the others. *)
let older = "Outputs are older than the file. Run all to update."

(* Why a cell whose source differs from the outputs it shows is stale; the cells
   below are stale for the change. *)
let edited = "edited since it ran"

(* [started t] holds once a run started: the first run sets the status as it
   ends. *)
let started (t : t) = t.status <> never_ran || Option.is_some t.in_cell

let view_cells (t : t) =
  let doc = t.doc in
  let cells = Array.of_list (Quill_doc.cells doc) in
  let n = Array.length cells in
  (* Once anything ran, a cell the file stores outputs for was not run since the
     file changed, and one it stores none for was not run yet. *)
  let unrun c =
    if not (Quill_doc.stale doc) then None
    else if t.status = never_ran then Some (Quill_html.Stale "")
    else if stores c then
      Some (Quill_html.Stale "not run since the file changed")
    else Some (Quill_html.Stale "not run yet")
  in
  let out =
    Array.map
      (fun (c : Quill_doc.cell) ->
        let mark = if stores c || started t then unrun c else None in
        { region = c.region; error_at = None; mark; inputs = []; took = None })
      cells
  in
  let figures = ref [] in
  let show j l ~stale =
    let cell, drawn, blocks = shown doc cells.(j) l ~stale in
    out.(j) <- cell;
    figures := drawn @ !figures;
    blocks
  in
  (* A value set for an input a cell read, which no run read since, makes the
     cell and the cells below it stale. *)
  let rec walk i stale blocked = function
    | l :: links
      when i < n && l.request = Notebook.request doc (i + 1) cells.(i) ->
        let stale =
          match stale with Some _ -> stale | None -> unset t.values l
        in
        let blocks = show i l ~stale in
        walk (i + 1) stale (if blocks then Some (i + 1) else None) links
    | _ -> (i, blocked)
  in
  let k, blocked = walk 0 None None t.links in
  let now = requests doc in
  let below = List.filter (fun (o, _) -> o >= k) (numbered t.links) in
  let live = place t.ran below now in
  let past =
    place t.past.against t.past.kept now
    |> List.filter (fun (j, _) -> not (List.mem_assoc j live))
  in
  let stale why =
    List.iter (fun (j, l) ->
        if j >= k && j < n then
          let why =
            if l.request.source = cells.(j).source then why j else edited
          in
          ignore (show j l ~stale:(Some why)))
  in
  (* A reason names a cell where it now is. The first cell that differs from the
     run is one that changed, or one that moved there when a cell above it went
     or came. *)
  let first j =
    if j = k then "a cell above changed" else strf "cell %d changed" (k + 1)
  in
  let past_why =
    let named, what = t.past.why in
    let moved = moves t.past.against now in
    match if named < Array.length moved then moved.(named) else None with
    | Some j -> strf "cell %d %s" (j + 1) what
    | None -> strf "a cell above %s" what
  in
  stale first live;
  stale (fun _ -> past_why) past;
  Option.iter
    (fun f ->
      for j = k to n - 1 do
        out.(j) <- { (out.(j)) with mark = Some (Blocked (strf "cell %d" f)) }
      done)
    blocked;
  Option.iter
    (fun upto ->
      for j = List.length t.links to min upto n - 1 do
        out.(j) <- { (out.(j)) with mark = Some Queued }
      done)
    t.upto;
  (Array.to_list out, !figures)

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
    | Some i -> strf "Running cell %d.%s" i t.note
    | None
      when t.status = never_ran && Quill_doc.stale t.doc
           && List.exists stores (Quill_doc.cells t.doc) ->
        older ^ t.note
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
    | Some (Run r), Run s ->
        Some (Run { from = min r.from s.from; upto = max r.upto s.upto })
    | None, a -> Some a);
  changed t

let run t k = locked t (fun () -> ask t (Run { from = k; upto = k }))

let all t =
  locked t @@ fun () ->
  let stopped = List.find_index (fun l -> l.stopped) t.links in
  let from = Option.fold ~none:the_end ~some:succ stopped in
  ask t (Run { from; upto = the_end })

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

(* [retarget a b k] is the cell, from 1, of the cells [b] where the cell [k] of
   the cells [a] now is, or else the nearest above it that stays. *)
let retarget a b k =
  if k = the_end then k
  else
    let moved = moves a b in
    let rec back o =
      if o < 0 then 0
      else match moved.(o) with Some j -> j + 1 | None -> back (o - 1)
    in
    back (min k (Array.length moved) - 1)

(* Call with the lock held. *)
let take_doc (t : t) doc =
  t.target <- retarget (requests t.doc) (requests doc) t.target;
  t.doc <- doc

let edit t doc =
  locked t @@ fun () ->
  let before = requests t.doc and now = requests doc in
  take_doc t doc;
  (match first_difference before now with
  | Some d
    when Option.is_some t.child && t.links <> []
         && d <= min t.target (List.length now) ->
      ask t (Run { from = d; upto = t.target })
  | _ -> ());
  changed t

let write ?run t doc =
  locked t @@ fun () ->
  take_doc t doc;
  Option.iter (fun k -> ask t (Run { from = k; upto = k })) run;
  changed t

(* [reads label l] holds when [l] read the input [label]. *)
let reads label (l : link) =
  List.exists (fun (i : Quill_protocol.input) -> i.label = label) l.inputs

let set t label value =
  locked t @@ fun () ->
  if List.assoc_opt label t.values <> Some value then begin
    t.values <- (label, value) :: List.remove_assoc label t.values;
    Option.iter
      (fun i -> ask t (Run { from = i + 1; upto = t.target }))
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

(* [shelve t doc ~kept why] keeps the links from cell [kept + 1] down, the
   runner's and the past ones, newest first, as the past links of [doc]'s cells,
   stale for [why]: the index of a cell of [doc], and what it did. Call with the
   lock held, before [t.ran] becomes [doc]'s. *)
let shelve t doc ~kept why =
  let now = requests doc in
  let live =
    place t.ran (List.filter (fun (o, _) -> o >= kept) (numbered t.links)) now
  in
  let past =
    place t.past.against t.past.kept now
    |> List.filter (fun (j, _) -> j >= kept && not (List.mem_assoc j live))
  in
  t.past <- { against = now; kept = live @ past; why }

(* [replace t doc ~libraries why] replaces the runner with a fresh one. *)
let replace t doc ~libraries why =
  let old =
    locked t @@ fun () ->
    let old = t.child in
    t.child <- None;
    t.late_stop <- false;
    shelve t doc ~kept:0 (0, "ran again");
    t.links <- [];
    t.ran <- requests doc;
    changed t;
    old
  in
  Option.iter Child.close old;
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
    | Run { from; _ }, Some child when Child.libraries child = libraries ->
        Some (from, child)
    | _ -> None
  in
  match reusable with
  | None -> replace t doc ~libraries ""
  | Some (k, child) -> (
      let ran = List.length t.links in
      let differs =
        first_difference
          (take ran (requests doc))
          (List.map (fun l -> l.request) t.links)
      in
      let from = Option.fold ~none:k ~some:(min k) differs in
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
                let why =
                  match differs with
                  | Some d -> (d - 1, "changed")
                  | None -> (kept, "ran again")
                in
                shelve t doc ~kept why;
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

(* [run_cells t doc child ~upto] runs the cells below the runner's links, one by
   one, to the cell [upto], until one fails or stops, or something else is asked
   for. *)
let rec run_cells t doc child ~upto =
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
  else if i > upto then set_status t (strf "Ran to cell %d." upto)
  else begin
    let c = List.nth cells (i - 1) in
    let off = match last with Some l -> l.off | None -> [] in
    let link =
      {
        request = Notebook.request doc i c;
        values = [];
        outputs = [];
        inputs = [];
        ended = None;
        stopped = false;
        off;
        took = None;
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
    | `Changed d -> set_status t (strf "Cell %d changed during the run." d)
    | `Run (unstop, link) -> run_link t doc child i link ~unstop ~upto
  end

and run_link t doc child i link ~unstop ~upto =
  let values = link.values in
  let start = Unix.gettimeofday () in
  let progress (shown : Child.shown) =
    locked t (fun () ->
        set_last t { link with outputs = shown.outputs; inputs = shown.inputs };
        changed t)
  in
  let shown, ended = Child.run ~progress ~unstop ~values child link.request in
  let took = Some (Unix.gettimeofday () -. start) in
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
      ask t (Run { from = i; upto });
    let outputs = shown.outputs and inputs = shown.inputs in
    set_last t
      { link with outputs; inputs; ended = Some ended; stopped; off; took };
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
  | Ok _ -> if continue then run_cells t doc child ~upto

let execute t ask =
  set_note t "";
  let doc = locked t (fun () -> t.doc) in
  match Declaration.libraries doc with
  | Error es ->
      set_status t
        (String.concat "\n"
           (List.map (Format.asprintf "%a" Quill_doc.pp_error) es))
  | Ok libraries -> (
      let upto = match ask with Run { upto; _ } -> upto | Fresh -> the_end in
      if prepare t doc ~libraries ask then
        match t.child with
        | Some child -> run_cells t doc child ~upto
        | None -> ())

let rec work t =
  let asked =
    locked t @@ fun () ->
    while Option.is_none t.asked && not t.closed do
      Condition.wait t.changed t.lock
    done;
    let asked = t.asked in
    t.asked <- None;
    (* The run's last cell is the session's target, and the cells it has yet to
       reach are queued. *)
    Option.iter
      (fun a ->
        let upto = match a with Run { upto; _ } -> upto | Fresh -> the_end in
        t.target <- upto;
        t.upto <- Some upto)
      asked;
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
          t.upto <- None;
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
      past = { against = []; kept = []; why = (0, "") };
      target = 0;
      upto = None;
      asked = None;
      working = false;
      in_cell = None;
      stopping = false;
      late_stop = false;
      status = never_ran;
      note = "";
      closed = false;
      thread = None;
      awaiting = [];
    }
  in
  t.thread <- Some (Thread.create work t);
  t

(* A condition variable has no timeout, so [await] blocks in [select] on a pipe
   of its own, which the next change writes. Every change moves the generation,
   so a readable pipe ends the wait. *)
let await ?(until = infinity) t g =
  let r, w = Child.creating (Unix.pipe ~cloexec:true) in
  let ready () = t.generation > g || t.closed in
  Fun.protect ~finally:(fun () ->
      locked t (fun () -> t.awaiting <- List.filter (( != ) w) t.awaiting);
      Unix.close r;
      Unix.close w)
  @@ fun () ->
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
