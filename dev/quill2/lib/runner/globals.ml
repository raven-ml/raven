(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Printers *)

(* The toplevel's table of printers cannot be read, so the runner mirrors it:
   each printer with the way to install it again. *)
type printer = { path : Path.t; install : unit -> unit }

let printer env lid =
  match Topprinters.find_printer env lid with
  | Error _ -> None
  | Ok (path, _) ->
      let install () =
        ignore (Topprinters.install Toploop.eval_value_path env lid)
      in
      Some { path; install }

let printer_path p = p.path
let current = ref []
let mem l p = List.exists (fun q -> Path.same p.path q.path) l

let removed p =
  current := List.filter (fun q -> not (Path.same p.path q.path)) !current

let installed p =
  removed p;
  current := p :: !current

let restore_printers target =
  List.iter
    (fun p ->
      if not (mem target p) then
        try Genprintval.User_printer.remove p.path with Not_found -> ())
    !current;
  List.iter
    (fun p -> if not (mem !current p) then p.install ())
    (List.rev target);
  current := target

(* Domain-local slots *)

external dls : unit -> Obj.t array = "%dls_get"

(* A key is its slot's index and its initializer, and a slot no key set holds a
   sentinel, as the standard library's [Domain.DLS] defines them. Slots from
   [first_slot] on are notebook code's. *)
let first_slot = ref max_int
let unset = ref (Obj.repr 0)
let index (key : _ Domain.DLS.key) = fst (Obj.magic key : int * Obj.t)

(* The array grows when a key past its end is set, and pads with the sentinel:
   setting [above] makes the slot of [below] one that holds it. *)
let find_slots () =
  let below = Domain.DLS.new_key (fun () -> ()) in
  let above = Domain.DLS.new_key (fun () -> ()) in
  Domain.DLS.set above ();
  unset := (dls ()).(index below);
  first_slot := index above + 1

(* The slots that hold a value, by index: a slot past the array's end and an
   unset one are the same. *)
let slots () =
  let all = dls () in
  let set = ref [] in
  for i = Array.length all - 1 downto !first_slot do
    if all.(i) != !unset then set := (i, all.(i)) :: !set
  done;
  (Walk.fingerprints [| (Some (Obj.repr !set), Walk.representation) |]).(0)

(* Printexc's printers *)

(* [Printexc] keeps its printers in an atomic list that only grows, and only the
   closure of [register_printer] holds it, as its one free variable after its
   code pointer and closure information. The list's identity says whether a
   printer was registered. *)
let printexc_atomic () =
  let closure = Obj.repr Printexc.register_printer in
  if Obj.tag closure <> Obj.closure_tag || Obj.size closure <> 3 then None
  else
    let atomic = Obj.field closure 2 in
    if Obj.is_block atomic && Obj.tag atomic = 0 && Obj.size atomic = 1 then
      Some atomic
    else None

let printexc_printers () = Obj.field (Option.get (printexc_atomic ())) 0

(* Weak type names *)

(* The compiler names a weak type variable from a counter that never goes back,
   so after a restore it would print [_weak2] where a fresh run prints [_weak1].
   Answers print the runner's names instead: the compiler's are keys, never
   reused, and the runner's are numbered in the order they are first printed,
   from state a checkpoint saves. *)
module String_map = Misc.Stdlib.String.Map

type weak_names = { names : string String_map.t; count : int }

let weak_names = ref { names = String_map.empty; count = 0 }

(* [generated name] holds for a name the compiler chose, [weak] and a number; a
   name the user wrote, as in [let r : 'a list ref = ref []], stays. *)
let generated name =
  let prefix = "weak" in
  let digits = String.length name - String.length prefix in
  digits > 0
  && String.starts_with ~prefix name
  && String.for_all
       (fun c -> c >= '0' && c <= '9')
       (String.sub name (String.length prefix) digits)

let weak_name name =
  match String_map.find_opt name !weak_names.names with
  | Some ours -> ours
  | None when not (generated name) -> name
  | None ->
      let count = !weak_names.count + 1 in
      let ours = "weak" ^ string_of_int count in
      weak_names :=
        { names = String_map.add name ours !weak_names.names; count };
      ours

open Outcometree

(* The traversals name in the order the outcome prints, so each sequences its
   parts with [let]. *)
let rec out_type = function
  | Otyp_var (true, name) -> Otyp_var (true, weak_name name)
  | Otyp_alias { non_gen; aliased; alias } ->
      let aliased = out_type aliased in
      let alias = if non_gen then weak_name alias else alias in
      Otyp_alias { non_gen; aliased; alias }
  | Otyp_arrow (l, a, b) ->
      let a = out_type a in
      Otyp_arrow (l, a, out_type b)
  | Otyp_class (id, tys) -> Otyp_class (id, List.map out_type tys)
  | Otyp_constr (id, tys) -> Otyp_constr (id, List.map out_type tys)
  | Otyp_manifest (a, b) ->
      let a = out_type a in
      Otyp_manifest (a, out_type b)
  | Otyp_object { fields; row } ->
      let fields = List.map (fun (n, ty) -> (n, out_type ty)) fields in
      let row =
        match row with Orow_open ty -> Orow_open (out_type ty) | r -> r
      in
      Otyp_object { fields; row }
  | Otyp_record labels ->
      Otyp_record
        (List.map (fun l -> { l with olab_type = out_type l.olab_type }) labels)
  | Otyp_sum cs -> Otyp_sum (List.map constructor cs)
  | Otyp_tuple tys ->
      Otyp_tuple (List.map (fun (l, ty) -> (l, out_type ty)) tys)
  | Otyp_variant (Ovar_fields fields, closed, tags) ->
      let field (n, b, tys) = (n, b, List.map out_type tys) in
      Otyp_variant (Ovar_fields (List.map field fields), closed, tags)
  | Otyp_variant (Ovar_typ ty, closed, tags) ->
      Otyp_variant (Ovar_typ (out_type ty), closed, tags)
  | Otyp_poly (vars, ty) -> Otyp_poly (vars, out_type ty)
  | Otyp_module p -> Otyp_module (package p)
  | Otyp_attribute (ty, a) -> Otyp_attribute (out_type ty, a)
  | Otyp_functor (l, id, p, ty) ->
      let p = package p in
      Otyp_functor (l, id, p, out_type ty)
  | ( Otyp_abstract | Otyp_open | Otyp_stuff _
    | Otyp_var (false, _)
    | Otyp_external _ ) as ty ->
      ty

and constructor c =
  let ocstr_args = List.map out_type c.ocstr_args in
  {
    c with
    ocstr_args;
    ocstr_return_type = Option.map out_type c.ocstr_return_type;
  }

and package p =
  let constraint_ (n, ty) = (n, out_type ty) in
  { p with opack_constraints = List.map constraint_ p.opack_constraints }

let param p =
  if p.ot_non_gen then { p with ot_name = weak_name p.ot_name } else p

let params = List.map param

let rec class_type = function
  | Octy_constr (id, tys) -> Octy_constr (id, List.map out_type tys)
  | Octy_arrow (l, ty, c) ->
      let ty = out_type ty in
      Octy_arrow (l, ty, class_type c)
  | Octy_signature (self, items) ->
      let self = Option.map out_type self in
      Octy_signature (self, List.map class_item items)

and class_item = function
  | Ocsg_constraint (a, b) ->
      let a = out_type a in
      Ocsg_constraint (a, out_type b)
  | Ocsg_method (n, p, v, ty) -> Ocsg_method (n, p, v, out_type ty)
  | Ocsg_value (n, m, v, ty) -> Ocsg_value (n, m, v, out_type ty)

let rec module_type = function
  | Omty_functor (arg, res) ->
      let arg = Option.map (fun (n, m) -> (n, module_type m)) arg in
      Omty_functor (arg, module_type res)
  | Omty_signature items -> Omty_signature (List.map sig_item items)
  | (Omty_abstract | Omty_ident _ | Omty_alias _) as m -> m

and sig_item = function
  | Osig_class (b, n, ps, c, r) ->
      let ps = params ps in
      Osig_class (b, n, ps, class_type c, r)
  | Osig_class_type (b, n, ps, c, r) ->
      let ps = params ps in
      Osig_class_type (b, n, ps, class_type c, r)
  | Osig_typext (e, status) ->
      let oext_type_params = params e.oext_type_params in
      let oext_args = List.map out_type e.oext_args in
      let oext_ret_type = Option.map out_type e.oext_ret_type in
      Osig_typext ({ e with oext_type_params; oext_args; oext_ret_type }, status)
  | Osig_modtype (n, m) -> Osig_modtype (n, module_type m)
  | Osig_module (n, m, r) -> Osig_module (n, module_type m, r)
  | Osig_type (d, r) ->
      let otype_params = params d.otype_params in
      let otype_type = out_type d.otype_type in
      let constraint_ (a, b) =
        let a = out_type a in
        (a, out_type b)
      in
      let otype_constraints = List.map constraint_ d.otype_constraints in
      Osig_type ({ d with otype_params; otype_type; otype_constraints }, r)
  | Osig_value v -> Osig_value { v with oval_type = out_type v.oval_type }
  | Osig_ellipsis -> Osig_ellipsis

let rename_weak = function
  | Ophr_eval (v, ty) -> Ophr_eval (v, out_type ty)
  | Ophr_signature items ->
      Ophr_signature (List.map (fun (item, v) -> (sig_item item, v)) items)
  | Ophr_exception _ as phrase -> phrase

(* State *)

type geometry = { box : Format.geometry; max_boxes : int; ellipsis : string }

type t = {
  warnings : Warnings.state;
  rectypes : bool;
  principal : bool;
  classic : bool;
  debug : bool;
  ppx : string list;
  depth : int;
  steps : int;
  printers : printer list;
  hooks : Hooks.state;
  labels : Quill2.Session.labels;
  std : geometry;
  err : geometry;
  random : Random.State.t;
  backtrace : bool;
  cwd : string;
  randomized : bool;
  printexc : Obj.t;
  slots : Walk.fingerprint;
  weak : weak_names;
}

let init () =
  find_slots ();
  match printexc_atomic () with
  | Some _ -> Ok ()
  | None -> Error "cannot find the printers Printexc.register_printer adds to"

let geometry ppf =
  {
    box = Format.pp_get_geometry ppf ();
    max_boxes = Format.pp_get_max_boxes ppf ();
    ellipsis = Format.pp_get_ellipsis_text ppf ();
  }

let set_geometry ppf g =
  Format.pp_set_geometry ppf ~max_indent:g.box.max_indent ~margin:g.box.margin;
  Format.pp_set_max_boxes ppf g.max_boxes;
  Format.pp_set_ellipsis_text ppf g.ellipsis

let save () =
  {
    warnings = Warnings.backup ();
    rectypes = !Clflags.recursive_types;
    principal = !Clflags.principal;
    classic = !Clflags.classic;
    debug = !Clflags.debug;
    ppx = !Clflags.all_ppx;
    depth = !Toploop.max_printer_depth;
    steps = !Toploop.max_printer_steps;
    printers = !current;
    hooks = Hooks.save ();
    labels = Quill2.Session.labels ();
    std = geometry Format.std_formatter;
    err = geometry Format.err_formatter;
    random = Random.get_state ();
    backtrace = Printexc.backtrace_status ();
    cwd = Sys.getcwd ();
    randomized = Hashtbl.is_randomized ();
    printexc = printexc_printers ();
    slots = slots ();
    weak = !weak_names;
  }

let restore t =
  Warnings.restore t.warnings;
  Clflags.recursive_types := t.rectypes;
  Clflags.principal := t.principal;
  Clflags.classic := t.classic;
  Clflags.debug := t.debug;
  Clflags.all_ppx := t.ppx;
  Toploop.max_printer_depth := t.depth;
  Toploop.max_printer_steps := t.steps;
  restore_printers t.printers;
  Hooks.restore t.hooks;
  Quill2.Session.restore t.labels;
  set_geometry Format.std_formatter t.std;
  set_geometry Format.err_formatter t.err;
  (* [set_state] copies, so the saved state stays as it was for the next
     restore. *)
  Random.set_state t.random;
  Printexc.record_backtrace t.backtrace;
  weak_names := t.weak;
  Sys.chdir t.cwd

let printers t = t.printers
let waits t = Hooks.waits t.hooks
let exception_printers t = t.printexc

let irreversible ~was now =
  if was.randomized <> now.randomized then Some "Hashtbl was randomized"
  else if was.printexc != now.printexc then
    Some "a printer was registered with Printexc"
  else if not (Walk.unchanged ~was:was.slots now.slots) then
    Some "domain-local state that notebook code made changed"
  else None
