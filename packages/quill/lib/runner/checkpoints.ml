(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Quill_protocol
module String_map = Misc.Stdlib.String.Map

(* The toplevel keeps one value per slot name. A [let], an [include], an [open]
   and a [module rec] name their slots by the bare name ([x], [M]); a [module],
   [class] or [exception] phrase by a unique one ([M/42]). A later binding
   overwrites a bare slot, whatever its kind, so a checkpoint keeps every bare
   slot set so far; unique slots keep their values, since no cell rebinds
   them. *)

(* A root is a value a toplevel name was bound to. It is held weakly: a
   checkpoint, a slot or a value still reaches it while a cell can, and once the
   GC collects it nothing can read it. *)
type root = {
  ident : Ident.t;
  bound : int; (* The cell that bound it. *)
  value : Obj.t Weak.t;
  shape : Walk.shape;
  everywhere : bool; (* Every cell reads it. *)
}

type checkpoint = {
  env : Env.t;
  values : Obj.t String_map.t; (* Every bare slot set so far. *)
  globals : Globals.t;
  roots : root array; (* In the order they were bound. *)
  prints : Walk.fingerprint array; (* Expected state of [roots]. *)
}

(* A weak type variable a cell's binding made, the id of the variable that stood
   for it at the last checkpoint, and the cell that fixed it, once one did.
   Unification links a variable to another, so the one that stands for it can
   change while it stays a variable. *)
type weak = {
  name : string;
  bound : int;
  ty : Types.type_expr;
  mutable id : int;
  mutable fixed : int option;
}

type t = {
  capture : Eval.capture;
  mutable checkpoints : checkpoint Dynarray.t;
      (* Checkpoint [floor + i] at index [i]. *)
  mutable floor : int; (* The checkpoints before [floor] are forgotten. *)
  mutable discarded : int list;
      (* Roots changed by discarded cells and unread below the restore point. *)
  mutable weak : weak list;
  reads : Ident.t list Ident.Tbl.t;
      (* What the cell that bound each name read. *)
}

let last t = t.floor + Dynarray.length t.checkpoints - 1
let get t k = Dynarray.get t.checkpoints (k - t.floor)
let slot id = Toploop.getvalue (Translmod.toplevel_name id)

let fingerprints roots =
  Walk.fingerprints (Array.map (fun r -> (Weak.get r.value 0, r.shape)) roots)

(* Taking a checkpoint *)

let held v =
  let w = Weak.create 1 in
  Weak.set w 0 (Some v);
  w

let named env id =
  match Env.find_value_by_name (Longident.Lident (Ident.name id)) env with
  | Pident id', _ -> Ident.same id id'
  | _ -> false
  | exception Not_found -> false

(* [root env bound id] is the root of [id], which cell [bound] bound, when it
   has a slot and its type may hold state. A module alias has no slot. A value
   that a later phrase of its cell shadowed has none either: its bare name's
   slot holds the later value, and a closure that captured it is walked. *)
let root env bound id =
  let make shape =
    Some
      { ident = id; bound; value = held (slot id); shape; everywhere = false }
  in
  let path = Path.Pident id in
  match Env.find_value path env with
  | { val_kind = Val_reg; val_type; _ } when named env id ->
      Option.bind (Walk.shape env val_type) make
  | _ -> None
  | exception Not_found -> (
      match Env.find_module path env with
      | { md_type = Mty_alias _; _ } -> None
      | _ -> Option.bind (Walk.module_shape env path) make
      | exception Not_found -> (
          match Env.find_class path env with
          | _ -> make Walk.representation
          | exception Not_found -> None))

(* [has_slot env id] holds when the toplevel keeps a value for [id], which [env]
   binds: a value that is not a primitive, a module that is not an alias, a
   class or an extension constructor. *)
let has_slot env id =
  let path = Path.Pident id in
  match Env.find_value path env with
  | { val_kind = Val_reg; _ } -> true
  | _ -> false
  | exception Not_found -> (
      match Env.find_module path env with
      | { md_type = Mty_alias _; _ } -> false
      | _ -> true
      | exception Not_found -> true)

(* [values env previous fresh] are the bare slots of [previous] and those
   [fresh] set. A slot no name reaches keeps its value, as it does in a fresh
   run: an alias's code reads the slot of the module it names. *)
let values env previous fresh =
  let add values id =
    let name = Translmod.toplevel_name id in
    if name <> Ident.name id || not (has_slot env id) then values
    else String_map.add name (Toploop.getvalue name) values
  in
  List.fold_left add previous fresh

(* [weak_vars bound previous env] are the weak type variables of what cell
   [bound] bound, in the types of its values and its modules' values. *)
let weak_vars bound previous env =
  let acc = ref [] in
  let visited = Hashtbl.create 16 in
  let rec walk name ty =
    let id = Types.get_id ty in
    if not (Hashtbl.mem visited id) then begin
      Hashtbl.add visited id ();
      (match Types.get_desc ty with
      | Tvar _ when Types.get_level ty <> Btype.generic_level ->
          acc := { name; bound; ty; id; fixed = None } :: !acc
      | _ -> ());
      Btype.iter_type_expr (walk name) ty
    end
  in
  let rec walk_module name = function
    | Types.Mty_signature sg ->
        List.iter
          (function
            | Types.Sig_value (_, vd, _) -> walk name vd.val_type
            | Sig_module (_, _, md, _, _) -> walk_module name md.md_type
            | _ -> ())
          sg
    | _ -> ()
  in
  List.iter
    (fun id ->
      let name = Ident.name id in
      let path = Path.Pident id in
      (match Env.find_value path env with
      | vd -> walk name vd.val_type
      | exception Not_found -> ());
      match Env.find_module path env with
      | md -> walk_module name md.md_type
      | exception Not_found -> ())
    (Env.diff previous env);
  !acc

let is_var w = match Types.get_desc w.ty with Tvar _ -> true | _ -> false

(* [fix bound weak] records in [weak] the variables cell [bound] fixed: those it
   made a type, and those it merged with another, which two variables standing
   for one variable show. Merged with a variable the cell made, as [List.length
   !r] links [r]'s to an instance, a variable stays as it was. *)
let fix bound weak =
  let open_ = List.filter (fun w -> Option.is_none w.fixed) weak in
  let was = Hashtbl.create 16 in
  List.iter
    (fun w ->
      let now = Types.get_id w.ty in
      if not (List.mem w.id (Hashtbl.find_all was now)) then
        Hashtbl.add was now w.id)
    open_;
  List.iter
    (fun w ->
      let merged = List.length (Hashtbl.find_all was (Types.get_id w.ty)) > 1 in
      if merged || not (is_var w) then w.fixed <- Some bound)
    open_;
  List.iter (fun w -> w.id <- Types.get_id w.ty) open_

(* [registered bound ~reads] is the root of the printers [Printexc] holds after
   cell [bound], which registered one: any exception a cell prints may call
   them, so every cell reads them, and what they read. *)
let registered t bound ~reads globals =
  let ident = Ident.create_local "Printexc.register_printer" in
  Ident.Tbl.replace t.reads ident reads;
  {
    ident;
    bound;
    value = held (Globals.exception_printers globals);
    shape = Walk.representation;
    everywhere = true;
  }

let take t ~reads =
  let previous = Dynarray.get_last t.checkpoints in
  let bound = last t + 1 in
  let env = !Toploop.toplevel_env in
  let globals = Globals.save () in
  let fresh = Env.diff previous.env env in
  List.iter (fun id -> Ident.Tbl.replace t.reads id reads) fresh;
  let printers =
    if
      Globals.exception_printers globals
      == Globals.exception_printers previous.globals
    then []
    else [ registered t bound ~reads globals ]
  in
  let roots =
    Array.concat
      [
        previous.roots;
        Array.of_list (List.filter_map (root env bound) fresh);
        Array.of_list printers;
      ]
  in
  fix bound t.weak;
  t.weak <- weak_vars bound previous.env env @ t.weak;
  let prints = fingerprints roots in
  (* A discarded write can still be in the heap. Keep the state a later reader
     should see. New roots only extend the array. *)
  List.iter (fun i -> prints.(i) <- previous.prints.(i)) t.discarded;
  Dynarray.add_last t.checkpoints
    { env; values = values env previous.values fresh; globals; roots; prints }

let create capture =
  Result.map
    (fun () ->
      let t =
        {
          capture;
          checkpoints = Dynarray.create ();
          floor = 0;
          discarded = [];
          weak = [];
          reads = Ident.Tbl.create 64;
        }
      in
      Dynarray.add_last t.checkpoints
        {
          env = !Toploop.toplevel_env;
          values = String_map.empty;
          globals = Globals.save ();
          roots = [||];
          prints = [||];
        };
      t)
    (Globals.init ())

let run t ~values cell =
  let ended, reads = Eval.cell t.capture ~values cell in
  take t ~reads;
  ended

(* The restore point *)

let rec transitive t seen = function
  | [] -> seen
  | id :: rest when Ident.Set.mem id seen -> transitive t seen rest
  | id :: rest ->
      let theirs = Option.value ~default:[] (Ident.Tbl.find_opt t.reads id) in
      transitive t (Ident.Set.add id seen) (theirs @ rest)

(* [reads_below t k cells] is what the cells below checkpoint [k] read, as it
   resolves them. *)
let reads_below t k cells =
  let cp = get t k in
  (* Printers and waits run in every cell. *)
  let toplevel path =
    let id = Path.head path in
    if Ident.global id then None else Some id
  in
  let printers =
    List.filter_map toplevel
      (List.map Globals.printer_path (Globals.printers cp.globals)
      @ Globals.waits cp.globals)
  in
  let everywhere =
    Array.to_list cp.roots
    |> List.filter_map (fun r -> if r.everywhere then Some r.ident else None)
  in
  let below = List.filteri (fun i _ -> i >= k) cells in
  transitive t Ident.Set.empty
    (everywhere @ printers @ List.concat_map (Reads.of_source cp.env) below)

(* [changed_by t k i] is the first cell after checkpoint [k] whose checkpoint
   shows root [i] changed. *)
let changed_by t k i =
  let was = (get t k).prints.(i) in
  let rec find m =
    if m > last t then None
    else if Walk.unchanged ~was (get t m).prints.(i) then find (m + 1)
    else Some m
  in
  find (k + 1)

(* [point t k cells] gives the checkpoint a read moves us back to, if any, and
   the roots left changed if we stay at [k]. *)
let point t k cells =
  let cp = get t k in
  let reads = reads_below t k cells in
  (* An append discards no cells. Only writes left by an earlier rewind can be
     stale, even when the runner cannot inspect a value. *)
  let append = k = last t in
  let now = if append then cp.prints else fingerprints cp.roots in
  (* [changes.(i)] is the first changed root that root [i] reaches, or [n] if
     none. *)
  let n = Array.length cp.roots in
  let changes = Array.make n n in
  if append then List.iter (fun i -> changes.(i) <- i) t.discarded;
  let earliest = ref (k, None) in
  let move bound why =
    if bound - 1 < fst !earliest then earliest := (bound - 1, Some why)
  in
  let discarded = ref [] in
  (* Each root names only earlier roots. Carry the earliest change through both
     walks, so an alias stays stale even if the first name of its block is later
     collected. *)
  Array.iteri
    (fun i (r : root) ->
      if (not append) && not (Walk.unchanged ~was:cp.prints.(i) now.(i)) then
        changes.(i) <- i;
      let inherit_change j = changes.(i) <- min changes.(i) changes.(j) in
      List.iter inherit_change (Walk.names cp.prints.(i));
      if not append then List.iter inherit_change (Walk.names now.(i));
      let j = changes.(i) in
      if j < n then
        if Ident.Set.mem r.ident reads then
          let { ident; bound; _ } = cp.roots.(j) in
          let name = Ident.name ident in
          move bound
            (if Walk.opaque now.(j) then Unobservable { name; bound }
             else Changed { name; bound; by = changed_by t k j })
        else discarded := i :: !discarded)
    cp.roots;
  List.iter
    (fun w ->
      let since = match w.fixed with Some c -> c > k | None -> false in
      if w.bound <= k && since then
        move w.bound (Retyped { name = w.name; bound = w.bound }))
    t.weak;
  (!earliest, !discarded)

let go_back t k =
  let cp = get t k in
  List.iter
    (fun id -> Toploop.setvalue (Translmod.toplevel_name id) (Obj.repr 0))
    (Env.diff cp.env !Toploop.toplevel_env);
  Toploop.toplevel_env := cp.env;
  String_map.iter Toploop.setvalue cp.values;
  Globals.restore cp.globals;
  Dynarray.truncate t.checkpoints (k - t.floor + 1);
  t.weak <- List.filter (fun w -> w.bound <= k) t.weak

let restore t ~cell ~cells =
  let rec seek k moved =
    if k < t.floor then
      Replace "the checkpoint the change needs was forgotten by Forget above"
    else if k < last t && not (Walk.alone ()) then
      Replace
        "another domain is running, so the runner cannot read the notebook's \
         state"
    else
      match point t k cells with
      | (earlier, why), _ when earlier < k -> seek earlier why
      | _ when k = last t -> Restored { kept = k; moved }
      | _, discarded -> (
          match
            Globals.irreversible ~was:(get t k).globals (Globals.save ())
          with
          | Some why -> Replace why
          | None ->
              go_back t k;
              t.discarded <- discarded;
              Restored { kept = k; moved })
  in
  if cell > last t && t.discarded = [] then
    Restored { kept = last t; moved = None }
  else seek (min (cell - 1) (last t)) None

let forget t k =
  let keep = min (k - 1) (last t) in
  if keep > t.floor then begin
    let kept = Dynarray.length t.checkpoints - (keep - t.floor) in
    t.checkpoints <-
      Dynarray.init kept (fun i ->
          Dynarray.get t.checkpoints (i + keep - t.floor));
    t.floor <- keep
  end
