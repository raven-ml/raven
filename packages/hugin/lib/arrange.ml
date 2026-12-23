(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_float_text
module Scale = Hugin_kit.Scale
module Text = Hugin_text.Text
open Common
open Channel
open Figure

(* Scopes *)

type key =
  | Node of id (* The whole figure at its root. *)
  | Cell of id
  | Panels_of of id * id (* Per panel of the mark, in the cell. *)
  | Panel of id * id (* The mark, the facet panel. *)

let equal_key k k' =
  match (k, k') with
  | Node a, Node b | Cell a, Cell b -> Nx.Ptree.Path.equal a b
  | Panels_of (a, b), Panels_of (a', b') | Panel (a, b), Panel (a', b') ->
      Nx.Ptree.Path.equal a a' && Nx.Ptree.Path.equal b b'
  | _ -> false

type shares = {
  figure : id; (* The root of the figure, an inset's own. *)
  given : (string * key) list; (* By shares, innermost first. *)
}

type env = {
  shares : shares;
  pending : string list; (* Independent names awaiting the node's children. *)
  cell : id; (* The innermost grid cell, or the root. *)
}

let key_of (env : env) name =
  match List.assoc_opt name env.shares.given with
  | Some k -> k
  | None -> if Role.by_cell name then Cell env.cell else Node env.shares.figure

(* [give keys env] is the shares of [env] with the scopes [keys] of names. *)
let give keys (env : env) = { env.shares with given = keys @ env.shares.given }

(* Contents *)

type occ = {
  mid : id;
  mark : mark;
  order : int;
  shares : shares;
  per_panel : string list;
  clipped : bool;
}

type content = {
  occs : occ list;
  guides : (id * guide * key) list; (* With the scope of the scale it names. *)
  frames : id list;
  coords : (id * Coord.t) list;
  held : (id * shares) list;
      (* The nodes that lie in the content, each with the scopes a channel there
         reads. *)
  insets : inset list;
}

and inset = {
  where : occ; (* It lies in the panels where this mark has a row. *)
  at : Hugin_gg.Box2.t; (* Its part of the panel. *)
  root : id;
  inner : shaped;
}

and shaped = { titles : (Text.Layout.halign * Text.t) list; body : body }
and body = Single of content | Arr of arr

and arr = {
  aid : id;
  nrows : int;
  ncols : int;
  cells : cell list;
  widths : float list option;
  heights : float list option;
  gap : float option;
}

and cell = {
  row : int;
  col : int;
  rows : int;
  cols : int;
  cid : id;
  s : shaped;
}

(* [readers c] is the marks of [c] and those that place its insets: what reads
   the scales of its panels. *)
let readers c = c.occs @ List.map (fun i -> i.where) c.insets
let single content = { titles = []; body = Single content }

let no_content =
  { occs = []; guides = []; frames = []; coords = []; held = []; insets = [] }

(* [map_contents f s] is [s] with [f] of its contents. An inset is a figure of
   its own: what changes the figure around it leaves it as it is. *)
let rec map_contents f s =
  match s.body with
  | Single c -> { s with body = Single (f c) }
  | Arr a ->
      let cells =
        List.map (fun cell -> { cell with s = map_contents f cell.s }) a.cells
      in
      { s with body = Arr { a with cells } }

let add_coord c = map_contents (fun ct -> { ct with coords = c :: ct.coords })

(* [clipped s] is [s] with the ink of each of its marks cut at its panels'
   boxes. A clip stays on its marks wherever a layer or a grid puts them. *)
let clipped =
  map_contents (fun c ->
      { c with occs = List.map (fun o -> { o with clipped = true }) c.occs })

(* [hold node s] places [node] in every content of [s]. *)
let hold node = map_contents (fun c -> { c with held = node :: c.held })

(* [rename old cid s] is [s] with the scopes of the cell [old] those of the cell
   [cid], where a layer broadcasts [old] into [cid]. *)
let rename old cid =
  let key = function
    | Cell c when Nx.Ptree.Path.equal c old -> Cell cid
    | k -> k
  in
  let shares s =
    { s with given = List.map (fun (n, k) -> (n, key k)) s.given }
  in
  let occ (o : occ) = { o with shares = shares o.shares } in
  map_contents (fun c ->
      {
        c with
        occs = List.map occ c.occs;
        insets = List.map (fun i -> { i with where = occ i.where }) c.insets;
        guides = List.map (fun (id, g, k) -> (id, g, key k)) c.guides;
        held = List.map (fun (id, s) -> (id, shares s)) c.held;
      })

(* Arranging *)

type read = Read : View.ident * 'a View.sort -> read

(* The state of a walk: the view binds read, the keys they read, the marks met
   and every node met, latest first. *)
type st = {
  view : View.t;
  mutable reads : read list;
  mutable marks : int;
  mutable nodes : id list;
}

let read_key st (k : _ View.key) =
  match
    List.find_opt (fun (Read (i, _)) -> View.equal_ident i k.ident) st.reads
  with
  | None -> st.reads <- Read (k.ident, k.sort) :: st.reads
  | Some (Read (_, s)) -> (
      match View.equal_sort s k.sort with
      | Some _ -> ()
      | None ->
          err "resolve" "the figure reads two keys %a of different sorts"
            View.pp_ident k.ident)

(* [force st f] is [f] with the binds at its head evaluated, through
   wrappers. *)
let rec force st = function
  | Bind (k, fn) ->
      read_key st k;
      force st (fn (View.get k st.view))
  | Title t -> Title { t with f = force st t.f }
  | Coord_sys (c, f) -> Coord_sys (c, force st f)
  | Clip f -> Clip (force st f)
  | Share (p, f) -> Share (p, force st f)
  | Span s -> Span { s with f = force st s.f }
  | Name (s, f) -> Name (s, force st f)
  | (Mark _ | Layer _ | Grid _ | Inset _ | Guide _ | Frame) as f -> f

(* [unwrap f] is the wrappers at the head of the forced [f], outermost first,
   and what they wrap. *)
let rec unwrap = function
  | ( Title { f; _ }
    | Coord_sys (_, f)
    | Clip f
    | Share (_, f)
    | Span { f; _ }
    | Name (_, f) ) as w ->
      let ws, core = unwrap f in
      (w :: ws, core)
  | (Mark _ | Layer _ | Grid _ | Bind _ | Inset _ | Guide _ | Frame) as f ->
      ([], f)

(* [given get f] is what [get] reads of the wrappers at the head of [f],
   outermost first. *)
let given get f = List.filter_map get (fst (unwrap f))
let names = given (function Name (s, _) -> Some s | _ -> None)

(* [children st parent fs] is [fs] forced, each with its id. *)
let children st parent fs =
  let named =
    List.mapi
      (fun i f ->
        let f = force st f in
        match names f with
        | [] -> (Nx.Ptree.Path.add (Index i) parent, f)
        | [ s ] -> (Nx.Ptree.Path.add (Field s) parent, f)
        | _ -> err "resolve" "the child %d of %a has two names" i pp_id parent)
      fs
  in
  let rec distinct = function
    | [] -> ()
    | (id, _) :: rest ->
        if List.exists (fun (id', _) -> Nx.Ptree.Path.equal id id') rest then
          err "resolve" "two children of %a are named %a" pp_id parent pp_id id;
        distinct rest
  in
  distinct named;
  named

(* [span_of id f] is the rows and columns the forced cell [f] of id [id]
   covers. *)
let span_of id f =
  match given (function Span s -> Some (s.rows, s.cols) | _ -> None) f with
  | [] -> (1, 1)
  | (r, c) :: spans -> (
      match List.find_opt (fun s -> s <> (r, c)) spans with
      | None -> (r, c)
      | Some (r', c') ->
          err "resolve" "%a has two spans, %d × %d and %d × %d" pp_id id r c r'
            c')

(* [scale_name b] is the name of the scale the channel of [b] reads, if any. *)
let scale_name (B b) =
  match (data b.ch, Role.scale b.role.use) with
  | Some d, Some default ->
      Some (Option.value ~default (Option.bind d.spec Scale.name))
  | _ -> None

let panels id s =
  let rec go acc pid s =
    match s.body with
    | Single c -> (pid, c) :: acc
    | Arr a ->
        List.fold_left (fun acc cell -> go acc cell.cid cell.s) acc a.cells
  in
  List.rev (go [] id s)

(* A layer repeats an inset in each cell of a grid. *)
let figures s =
  let rec add acc id s =
    if List.exists (fun (id', _) -> Nx.Ptree.Path.equal id id') acc then acc
    else
      List.fold_left
        (fun acc (_, c) ->
          List.fold_left (fun acc i -> add acc i.root i.inner) acc c.insets)
        ((id, s) :: acc) (panels id s)
  in
  List.rev (add [] Nx.Ptree.Path.root s)

(* [reads s] is the scales the marks of [s] read, each with whether a position
   or facet role reads it. *)
let reads s =
  let read (B b as bd) =
    let placing = Role.shown_on b.role.use <> Some `Legend in
    Option.map (fun s -> (s, placing)) (scale_name bd)
  in
  List.concat_map
    (fun (_, c) ->
      List.concat_map
        (fun o -> List.filter_map read o.mark.bindings)
        (readers c))
    (panels Nx.Ptree.Path.root s)

(* [check_share id pairs f s] checks the shares [pairs] of the node [id] over
   [f], arranged as [s]. *)
let check_share id pairs f s =
  let reads = reads s in
  let core = snd (unwrap f) in
  let within =
    List.concat (given (function Share (ps, _) -> Some ps | _ -> None) f)
  in
  List.iter
    (fun (name, (sh : sharing)) ->
      if not (List.mem_assoc name reads) then
        err "resolve" "%a shares the scale %S, which nothing under it reads"
          pp_id id name;
      if List.exists (fun (n, sh') -> String.equal n name && sh' <> sh) within
      then
        err "resolve" "%a makes the scale %S both shared and independent" pp_id
          id name;
      match sh with
      | `Independent
        when (match core with Layer _ -> true | _ -> false)
             && List.exists (fun (n, p) -> String.equal n name && p) reads ->
          err "resolve"
            "%a makes the scale %S independent per layer child, but a position \
             or facet reads it"
            pp_id id name
      | _ -> ())
    pairs

(* A position or facet shared by a grid cell is that cell's scope: the scope its
   grid gives the cell when it keeps the name per cell, and the one a layer
   broadcasting the grid renames. *)
let share_env (env : env) id pairs =
  let key name =
    if Role.by_cell name && Nx.Ptree.Path.equal env.cell id then Cell id
    else Node id
  in
  List.fold_left
    (fun (env : env) (name, (s : sharing)) ->
      match s with
      | `Shared ->
          {
            env with
            shares = give [ (name, key name) ] env;
            pending =
              List.filter (fun n -> not (String.equal n name)) env.pending;
          }
      | `Independent -> { env with pending = name :: env.pending })
    env pairs

let child_env (env : env) ~cell id =
  let key name = if cell && Role.by_cell name then Cell id else Node id in
  let shares = give (List.map (fun n -> (n, key n)) env.pending) env in
  { shares; pending = []; cell = (if cell then id else env.cell) }

let equal_title (a, t) (a', t') = equal_halign a a' && Text.equal t t'

let pp_title ppf ((align : Text.Layout.halign), t) =
  Format.fprintf ppf "%a%s" Text.pp t
    (match align with
    | `Left -> ""
    | `Center -> " centred"
    | `Right -> " on the right")

let pp_floats ppf l =
  let sep ppf () = Format.pp_print_string ppf "; " in
  Format.fprintf ppf "[%a]" (Format.pp_print_list ~pp_sep:sep Float_print.pp) l

(* [agree lid what equal pp vs] is the one value of [vs], the settings [what]
   that children of the layer [lid] give, if any gives one. *)
let agree lid what equal pp = function
  | [] -> None
  | v :: vs -> (
      match List.find_opt (fun v' -> not (equal v v')) vs with
      | None -> Some v
      | Some v' ->
          err "resolve" "the children of %a have two %s, %a and %a" pp_id lid
            what pp v pp v')

let concat cs =
  List.fold_right
    (fun c acc ->
      {
        occs = c.occs @ acc.occs;
        guides = c.guides @ acc.guides;
        frames = c.frames @ acc.frames;
        coords = c.coords @ acc.coords;
        held = c.held @ acc.held;
        insets = c.insets @ acc.insets;
      })
    cs no_content

(* [layer_shaped lid shares children] is the layer [lid] of [children], [shares]
   the scopes of the layer. *)
let rec layer_shaped lid shares (children : shaped list) =
  (* Titles lift one at a time, outermost first: equal ones lift as one. *)
  let rec lift titles =
    let outer = List.filter_map (fun ts -> List.nth_opt ts 0) titles in
    match agree lid "titles" equal_title pp_title outer with
    | None -> []
    | Some t ->
        t :: lift (List.map (function [] -> [] | _ :: ts -> ts) titles)
  in
  let titles = lift (List.map (fun s -> s.titles) children) in
  let children = List.map (fun s -> { s with titles = [] }) children in
  let arrs =
    List.filter_map
      (fun s -> match s.body with Arr a -> Some a | Single _ -> None)
      children
  in
  match arrs with
  | [] ->
      let contents =
        List.filter_map
          (fun s -> match s.body with Single c -> Some c | Arr _ -> None)
          children
      in
      { titles; body = Single (concat contents) }
  | _ -> { titles; body = Arr (broadcast lid shares children arrs) }

and broadcast lid shares children arrs =
  let dim d d' =
    if d = d' || d' = 1 then d
    else if d = 1 then d'
    else
      err "resolve" "the arrangements of the children of %a do not broadcast"
        pp_id lid
  in
  let nrows = List.fold_left (fun d a -> dim d a.nrows) 1 arrs in
  let ncols = List.fold_left (fun d a -> dim d a.ncols) 1 arrs in
  (* Under nx's rule a figure of one cell repeats into none beside a grid of
     none, which would drop it. *)
  let has_cells s =
    match s.body with Single _ -> true | Arr a -> a.nrows * a.ncols > 0
  in
  if nrows * ncols = 0 && List.exists has_cells children then
    err "resolve" "a child of %a with cells is layered with a grid of none"
      pp_id lid;
  let layout a = List.map (fun c -> (c.row, c.col, c.rows, c.cols)) a.cells in
  let spanned a = List.exists (fun c -> c.rows > 1 || c.cols > 1) a.cells in
  let cell_at a r c =
    let r = if a.nrows = 1 then 0 else r and c = if a.ncols = 1 then 0 else c in
    List.find (fun cell -> cell.row = r && cell.col = c) a.cells
  in
  let positions =
    match List.find_opt spanned arrs with
    | None ->
        List.concat
          (List.init nrows (fun r -> List.init ncols (fun c -> (r, c, 1, 1))))
    | Some a ->
        if List.exists (fun a' -> layout a' <> layout a) arrs then
          err "resolve"
            "a grid with spans under %a broadcasts with a grid of other cells"
            pp_id lid;
        layout a
  in
  let cells =
    List.mapi
      (fun k (row, col, rows, cols) ->
        let cid = Nx.Ptree.Path.(add (Index k) (add (Field "cell") lid)) in
        let parts =
          List.map
            (fun s ->
              match s.body with
              | Single _ -> s
              | Arr a ->
                  let cell = cell_at a row col in
                  rename cell.cid cid cell.s)
            children
        in
        let s = hold (cid, shares) (layer_shaped cid shares parts) in
        { row; col; rows; cols; cid; s })
      positions
  in
  (* A track that repeats keeps its weight. *)
  let weights what n get =
    let repeated a =
      Option.map
        (function [ w ] -> List.init n (fun _ -> w) | ws -> ws)
        (get a)
    in
    agree lid what (List.equal Float.equal) pp_floats
      (List.filter_map repeated arrs)
  in
  {
    aid = lid;
    nrows;
    ncols;
    cells;
    widths = weights "widths" ncols (fun a -> a.widths);
    heights = weights "heights" nrows (fun a -> a.heights);
    gap =
      agree lid "gaps" Float.equal Float_print.pp
        (List.filter_map (fun a -> a.gap) arrs);
  }

(* [whole id] is the scopes at the root [id] of a figure. *)
let whole id = { shares = { figure = id; given = [] }; pending = []; cell = id }

(* [walk st env ~in_cell id f] is the forced [f] of id [id] arranged in [env];
   wrappers have their child's id. *)
let rec walk st (env : env) ~in_cell id f =
  let record () = st.nodes <- id :: st.nodes in
  let here = [ (id, env.shares) ] in
  let occ mark =
    st.marks <- st.marks + 1;
    {
      mid = id;
      mark;
      order = st.marks;
      shares = env.shares;
      per_panel = env.pending;
      clipped = false;
    }
  in
  match f with
  | Mark mark ->
      record ();
      single { no_content with occs = [ occ mark ]; held = here }
  | Guide g ->
      record ();
      let guides = [ (id, g, key_of env g.scale) ] in
      single { no_content with guides; held = here }
  | Frame ->
      record ();
      single { no_content with frames = [ id ]; held = here }
  | Title t ->
      let s = walk st env ~in_cell id t.f in
      { s with titles = (t.align, t.text) :: s.titles }
  | Coord_sys (c, f) -> add_coord (id, c) (walk st env ~in_cell id f)
  | Clip f -> clipped (walk st env ~in_cell id f)
  | Share (pairs, f) ->
      let s = walk st (share_env env id pairs) ~in_cell id f in
      check_share id pairs f s;
      s
  | Span { f; _ } ->
      if not in_cell then err "resolve" "%a spans cells outside a grid" pp_id id;
      walk st env ~in_cell id f
  | Name (_, f) -> walk st env ~in_cell id f
  | Inset { where; at; f } ->
      record ();
      let where = occ where in
      let inset (root, f) =
        { where; at; root; inner = walk st (whole root) ~in_cell:false root f }
      in
      let insets = List.map inset (children st id [ f ]) in
      single { no_content with insets; held = here }
  | Bind _ -> walk st env ~in_cell id (force st f)
  | Layer [] ->
      record ();
      single { no_content with held = here }
  | Layer fs ->
      record ();
      (* A layer lies where its children lie, reading the scopes a channel of
         each child reads there. *)
      layer_shaped id env.shares
        (List.map
           (fun (cid, f) ->
             let env = child_env env ~cell:false cid in
             walk st env ~in_cell:false cid f |> hold (id, env.shares))
           (children st id fs))
  | Grid g ->
      record ();
      walk_grid st env id g.rows g.widths g.heights g.gap

and walk_grid st (env : env) id rows widths heights gap =
  let nrows = List.length rows in
  let covered = Hashtbl.create 16 in
  let cells = ref [] in
  let rec split n l =
    match l with
    | x :: l when n > 0 ->
        let a, b = split (n - 1) l in
        (x :: a, b)
    | _ -> ([], l)
  in
  let rec regroup rows cs =
    match rows with
    | [] -> []
    | row :: rows ->
        let row, cs = split (List.length row) cs in
        row :: regroup rows cs
  in
  let rows = regroup rows (children st id (List.concat rows)) in
  List.iteri
    (fun r row ->
      let col = ref 0 in
      List.iter
        (fun (cid, c) ->
          while Hashtbl.mem covered (r, !col) do
            incr col
          done;
          let rs, cs = span_of cid c in
          if r + rs > nrows then
            err "resolve" "the span %a reaches past the last row" pp_id cid;
          for i = r to r + rs - 1 do
            for j = !col to !col + cs - 1 do
              if Hashtbl.mem covered (i, j) then
                err "resolve" "the span %a covers another cell" pp_id cid;
              Hashtbl.add covered (i, j) ()
            done
          done;
          let env = child_env env ~cell:true cid in
          let s = walk st env ~in_cell:true cid c |> hold (id, env.shares) in
          cells :=
            { row = r; col = !col; rows = rs; cols = cs; cid; s } :: !cells;
          col := !col + cs)
        row)
    rows;
  let width r =
    let rec count j = if Hashtbl.mem covered (r, j) then count (j + 1) else j in
    count 0
  in
  let ncols = if nrows = 0 then 0 else width 0 in
  for r = 0 to nrows - 1 do
    if width r <> ncols then
      err "resolve" "the rows of %a cover different numbers of columns" pp_id id
  done;
  if Hashtbl.length covered <> nrows * ncols then
    err "resolve" "the rows of %a cover different numbers of columns" pp_id id;
  let check what ws k =
    match ws with
    | Some ws when List.length ws <> k ->
        err "resolve" "%a has %d %s for %d tracks" pp_id id (List.length ws)
          what k
    | _ -> ()
  in
  check "widths" widths ncols;
  check "heights" heights nrows;
  {
    titles = [];
    body =
      Arr
        {
          aid = id;
          nrows;
          ncols;
          cells = List.rev !cells;
          widths;
          heights;
          gap;
        };
  }

type t = { shaped : shaped; order : id list; reads : read list }

let arrange view figure =
  let st = { view; reads = []; marks = 0; nodes = [] } in
  let f = force st figure in
  (match names f with
  | _ :: _ :: _ -> err "resolve" "the root has two names"
  | _ -> ());
  let root = Nx.Ptree.Path.root in
  let shaped = walk st (whole root) ~in_cell:false root f in
  { shaped; order = List.rev st.nodes; reads = st.reads }
