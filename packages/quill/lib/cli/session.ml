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

(* A run and a view of the same revision share its cells, their requests and one
   check of the stamp. Placing earlier outputs needs only the requests, so the
   session can let go of older documents. *)
type revision = {
  doc : Quill_doc.t;
  cells : Quill_doc.cell array;
  requests : Quill_protocol.cell array;
  stale : bool;
}

let revision doc =
  let cells = Array.of_list (Quill_doc.cells doc) in
  let requests = Array.mapi (fun i -> Notebook.request doc (i + 1)) cells in
  { doc; cells; requests; stale = Quill_doc.stale doc }

(* Links of earlier runs, each with its cell's index in [against], the requests
   of the notebook when they were kept, which places them in a notebook changed
   since. [first] is the index where the runner went back to, [edited] whether
   that cell changed. A run can stop before it reaches that cell. *)
type shelf = {
  against : Quill_protocol.cell array;
  kept : (int * link) list;
  first : int;
  edited : bool;
}

(* [links] are the cells the runner ran, from the first; while [child] lives,
   its checkpoints are theirs. After the runner died they stay, to be shown,
   until the next run. [ran] is the requests of the notebook the links ran from,
   which places them in a notebook changed since: the links agree with its first
   cells. [past] holds the links of earlier runs below them. [target] is the
   last cell, from 1, of the last run, in [current]'s cells, or {!the_end}.
   [working] holds the requests and last cell of the run in progress, before any
   edits during the run. [in_cell] holds while a cell runs. *)
type t = {
  runner : check:(unit -> unit) -> string list -> (string, string) result;
  lock : Mutex.t;
  changed : Condition.t;
  mutable generation : int;
  mutable current : revision;
  mutable values : (string * string) list; (* Of inputs, by label. *)
  mutable child : Child.t option;
  mutable links : link list;
  mutable ran : Quill_protocol.cell array;
  mutable past : shelf;
  mutable target : int;
  mutable asked : ask option;
  mutable working : (Quill_protocol.cell array * int) option;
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

let busy t = Option.is_some t.working || Option.is_some t.asked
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
let moves (a : Quill_protocol.cell array) (b : Quill_protocol.cell array) =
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

(* [below t ~kept now] places the links below the prefix that stays, the
   runner's first, then earlier runs' where the runner has none. The same moves
   place the cell that made the earlier links stale. *)
let below t ~kept now =
  let place before links =
    let moved = moves before now in
    let at i = if i < Array.length moved then moved.(i) else None in
    let placed =
      List.filter_map (fun (i, l) -> Option.map (fun j -> (j, l)) (at i)) links
    in
    (placed, at)
  in
  let live, run_at =
    List.drop kept t.links
    |> List.mapi (fun i l -> (kept + i, l))
    |> place t.ran
  in
  let past, at = place t.past.against t.past.kept in
  let past =
    List.filter (fun (j, _) -> j >= kept && not (List.mem_assoc j live)) past
  in
  ((live, run_at), (past, at))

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
  let { doc; cells; requests = now; stale } = t.current in
  let n = Array.length cells in
  (* Once anything ran, a cell the file stores outputs for was not run since the
     file changed, and one it stores none for was not run yet. *)
  let unrun c =
    if not stale then None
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
    | l :: links when i < n && l.request = now.(i) ->
        let stale =
          match stale with Some _ -> stale | None -> unset t.values l
        in
        let blocks = show i l ~stale in
        walk (i + 1) stale (if blocks then Some (i + 1) else None) links
    | _ -> (i, blocked)
  in
  let k, blocked = walk 0 None None t.links in
  let (live, run_at), (past, past_at) = below t ~kept:k now in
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
    let { first; edited; _ } = t.past in
    let name what =
      match past_at first with
      | Some j -> strf "cell %d %s" (j + 1) what
      | None -> strf "a cell above %s" what
    in
    if edited then name "changed"
    else
      (* Stop can cancel the rerun after the restore. A later run may start with
         a different cell at the same position. *)
      match List.nth_opt t.links first with
      | Some l
        when first < Array.length t.past.against
             && t.past.against.(first) = l.request
             && run_at first = past_at first ->
          name "ran again"
      | _ -> ""
  in
  stale first live;
  stale (fun _ -> past_why) past;
  Option.iter
    (fun f ->
      for j = k to n - 1 do
        out.(j) <- { (out.(j)) with mark = Some (Blocked (strf "cell %d" f)) }
      done)
    blocked;
  (* The queue belongs to the notebook that started the run. Before the runner
     is ready, its links may still belong to an earlier notebook. *)
  Option.iter
    (fun (asked, upto) ->
      let at =
        if asked = t.ran then run_at
        else
          let moved = moves asked now in
          Array.get moved
      in
      for i = List.length t.links to min upto (Array.length asked) - 1 do
        match at i with
        | None -> ()
        | Some j -> out.(j) <- { (out.(j)) with mark = Some Queued }
      done)
    t.working;
  let name i =
    match run_at (i - 1) with
    | Some j -> strf "cell %d" (j + 1)
    | None -> "a cell from an earlier version"
  in
  (Array.to_list out, !figures, Option.map name t.in_cell)

let view (t : t) =
  locked t @@ fun () ->
  let cells, figures, running = view_cells t in
  let status =
    match running with
    | Some cell when t.stopping ->
        strf
          "Stopping %s: it stops once its OCaml code runs. Stop again kills \
           the runner."
          cell
    | Some cell -> strf "Running %s.%s" cell t.note
    | None
      when t.status = never_ran && t.current.stale
           && Array.exists stores t.current.cells ->
        older ^ t.note
    | None -> t.status ^ t.note
  in
  {
    doc = t.current.doc;
    cells;
    values = t.values;
    figures;
    busy = busy t;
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
  if Option.is_some t.working then Option.iter Child.abort t.child

let stop t =
  locked t @@ fun () ->
  t.asked <- None;
  if Option.is_some t.working then
    begin match t.in_cell with
    | Some _ when t.stopping -> Option.iter Child.abort t.child
    | Some _ ->
        t.stopping <- true;
        Option.iter Child.interrupt t.child
    | None -> t.stopping <- true
    end;
  changed t

(* The first cell, from 1, at which the two revisions differ through [upto]. A
   missing cell differs from a present one. *)
let first_difference ?(upto = the_end) a b =
  let n = min upto (Array.length a) and m = min upto (Array.length b) in
  let rec go i =
    if i = n && i = m then None
    else if i = n || i = m || a.(i) <> b.(i) then Some (i + 1)
    else go (i + 1)
  in
  if a == b then None else go 0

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
let take_doc t next =
  t.target <- retarget t.current.requests next.requests t.target;
  t.current <- next

let edit t doc =
  let next = revision doc in
  locked t @@ fun () ->
  let before = t.current.requests in
  take_doc t next;
  (match first_difference before next.requests with
  | Some d
    when Option.is_some t.child && t.links <> []
         && d <= min t.target (Array.length next.requests) ->
      ask t (Run { from = d; upto = t.target })
  | _ -> ());
  changed t

let write ?run t doc =
  let next = revision doc in
  locked t @@ fun () ->
  take_doc t next;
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

(* [shelve t book ~kept ~edited] keeps the first [kept] links on the runner and
   saves the rest with earlier runs' outputs at their places in [book]. Call
   with the lock held. *)
let shelve t book ~kept ~edited =
  let now = book.requests in
  let (live, _), (past, _) = below t ~kept now in
  t.past <- { against = now; kept = live @ past; first = kept; edited };
  t.links <- List.take kept t.links;
  t.ran <- now

(* [replace t book ~libraries why] replaces the runner with a fresh one. *)
let replace t book ~libraries why =
  let old =
    locked t @@ fun () ->
    let old = t.child in
    t.child <- None;
    t.late_stop <- false;
    shelve t book ~kept:0 ~edited:false;
    changed t;
    old
  in
  Option.iter Child.close old;
  (* Until a runner is ready, only the worker owns its process. The same
     cancellation check covers waiting for the cache lock, the build and the
     first reply. Check again as the session takes ownership. *)
  let exception Cancelled in
  let cancelled () = t.closed || t.stopping || t.asked = Some Fresh in
  let check () = if locked t cancelled then raise Cancelled in
  let start () =
    check ();
    Result.bind (t.runner ~check libraries) (fun runner ->
        Notebook.spawn ~check ~runner ~libraries book.doc)
  in
  let stopped = "Stopped before cell 1." in
  let result = try start () with Cancelled -> Error stopped in
  let keep =
    locked t @@ fun () ->
    if cancelled () then begin
      if t.stopping then t.status <- stopped;
      false
    end
    else
      match result with
      | Error e ->
          t.status <- e;
          false
      | Ok child ->
          t.child <- Some child;
          t.note <- why;
          changed t;
          true
  in
  if not keep then Result.iter Child.kill result;
  keep

(* [prepare t book ~libraries ask] readies the runner for [ask]: a fresh one, or
   the one there, gone back to the restore point. It is [false] when nothing can
   run. *)
let prepare t book ~libraries ask =
  let reusable =
    match (ask, t.child) with
    | Run { from; _ }, Some child when Child.libraries child = libraries ->
        Some (from, child)
    | _ -> None
  in
  match reusable with
  | None -> replace t book ~libraries ""
  | Some (k, child) -> (
      let ran = List.length t.links in
      let differs = first_difference book.requests t.ran in
      let from = Option.fold ~none:k ~some:(min k) differs in
      (* A run starts at the latest at the first stale cell. *)
      let stale =
        locked t @@ fun () ->
        List.find_index (fun l -> Option.is_some (unset t.values l)) t.links
      in
      let from =
        Option.fold ~none:from ~some:(fun j -> min from (j + 1)) stale
      in
      (* After a rewind that kept some cells, even an edit below the last run
         cell can introduce a read of a discarded write. *)
      if from > ran && Option.is_none differs then true
      else
        let sources =
          Array.fold_right
            (fun (c : Quill_doc.cell) acc -> c.source :: acc)
            book.cells []
        in
        match Child.restore child ~cell:from ~cells:sources with
        | Ok (Restored { kept; _ }) when kept = ran -> true
        | Ok (Restored { kept; moved }) ->
            locked t (fun () ->
                shelve t book ~kept ~edited:(differs = Some (kept + 1));
                t.note <- moved_note kept moved;
                changed t);
            true
        | Ok (Replace why) ->
            replace t book ~libraries (strf " In a fresh runner: %s." why)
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

let set_last t l =
  t.links <- List.take (List.length t.links - 1) t.links @ [ l ]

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

(* [run_cells t book child ~upto] runs the cells below the runner's links, one
   by one, to the cell [upto], until one fails or stops, or something else is
   asked for. *)
let rec run_cells t (book : revision) child ~upto =
  let cells = book.cells in
  let i = List.length t.links + 1 in
  let last = match List.rev t.links with l :: _ -> Some l | [] -> None in
  let blocked =
    match last with Some l -> blocks book.doc cells.(i - 2) l | None -> false
  in
  if blocked then set_status t (strf "Cell %d failed." (i - 1))
  else if i > Array.length cells then set_status t "Ran every cell."
  else if i > upto then set_status t (strf "Ran to cell %d." upto)
  else begin
    let off = match last with Some l -> l.off | None -> [] in
    let link =
      {
        request = book.requests.(i - 1);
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
        match first_difference ~upto:i book.requests t.current.requests with
        | Some d -> `Changed d
        | None -> begin
            let link = { link with values = t.values } in
            t.links <- t.links @ [ link ];
            t.ran <- book.requests;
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
    | `Run (unstop, link) -> run_link t book child i link ~unstop ~upto
  end

and run_link t book child i link ~unstop ~upto =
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
  | Ok _ -> if continue then run_cells t book child ~upto

let execute t (book : revision) ask ~upto =
  set_note t "";
  match Declaration.libraries book.doc with
  | Error es ->
      set_status t
        (String.concat "\n"
           (List.map (Format.asprintf "%a" Quill_doc.pp_error) es))
  | Ok libraries -> (
      if prepare t book ~libraries ask then
        match t.child with
        | Some child -> run_cells t book child ~upto
        | None -> ())

let rec work t =
  let asked =
    locked t @@ fun () ->
    while Option.is_none t.asked && not t.closed do
      Condition.wait t.changed t.lock
    done;
    match t.asked with
    | None -> None
    | Some _ when t.closed -> None
    | Some a ->
        let upto = match a with Run { upto; _ } -> upto | Fresh -> the_end in
        t.asked <- None;
        t.target <- upto;
        t.working <- Some (t.current.requests, upto);
        t.stopping <- false;
        changed t;
        Some (a, t.current, upto)
  in
  match asked with
  | None -> ()
  | Some (a, book, upto) ->
      (try execute t book a ~upto
       with exn -> set_status t ("quill failed: " ^ Printexc.to_string exn));
      locked t (fun () ->
          t.working <- None;
          t.in_cell <- None;
          t.stopping <- false;
          changed t);
      work t

let create ~runner doc =
  let current = revision doc in
  let t =
    {
      runner;
      lock = Mutex.create ();
      changed = Condition.create ();
      generation = 0;
      current;
      values = [];
      child = None;
      links = [];
      ran = current.requests;
      past = { against = [||]; kept = []; first = 0; edited = false };
      target = 0;
      asked = None;
      working = None;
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
  while busy t && not t.closed do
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
