(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module D = Nx_array.Dtype

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

(* Paths *)

module Path = struct
  type seg = Value.seg = Field of string | Index of int

  (* The steps from the part back to the root, so that [add] shares. *)
  type t = Value.path

  let root = []
  let v segs = List.rev segs
  let add seg p = seg :: p
  let segments p = List.rev p

  let seg_equal a b =
    match (a, b) with
    | Field a, Field b -> String.equal a b
    | Index a, Index b -> Int.equal a b
    | Field _, Index _ | Index _, Field _ -> false

  let equal p q = List.equal seg_equal p q
  let seg_string = function Field s -> s | Index i -> string_of_int i
  let to_string p = String.concat "." (List.rev_map seg_string p)
  let pp ppf p = Format.pp_print_string ppf (to_string p)

  (* [p] as its steps, as [[a; b]], for paths that print alike. *)
  let pp_steps ppf p =
    Format.fprintf ppf "[%s]" (String.concat "; " (List.rev_map seg_string p))
end

type report = Value.report =
  | Int of int
  | Case of string
  | Present of bool
  | Length of int

type visit = Leaf of Path.t | Report of Path.t * report

type ('d, 'e) visitor = ('d, 'e) Value.visitor = {
  by : string;
  tensor : 'v 's. Path.t -> ('v, 's, 'd) Value.t -> ('v, 's, 'e) Value.t;
  report : Path.t -> report -> unit;
}

(* A description is its walk: [w v p x] walks [x] at [p] with [v]. *)
type ('s, 'd) t = ('d, 'd) visitor -> Path.t -> 's -> 's

let same _ x = x
let unreported _ _ = ()
let kept ~by = { by; tensor = same; report = unreported }

(* Represented values

   A value of a representation that walks reports its owner's name and its dtype
   as a case, then is its owner's walk with a cursor's visitor at its path: its
   parts as fixed arrays under the path, the value rebuilt at [dt]. The walk
   reaches no position of a parameter, so the cursor's leaf is never called, and
   a walk that reaches the value with a cursor gives it that one. A value of a
   representation without a walk is left to the visitor. It allocates nothing
   for any other value. *)

(* The case of [r]'s values of the dtype named [d], made once: a walk of a
   represented value reports it each time it reaches one. *)
let case r name d =
  let rec find = function
    | (d', c) :: _ when d' == d -> c
    | _ :: rest -> find rest
    | [] ->
        let c = Case (name ^ " " ^ d) in
        let known = Atomic.get r.Value.cases in
        ignore (Atomic.compare_and_set r.cases known ((d, c) :: known));
        c
  in
  find (Atomic.get r.cases)

(* Whether a representation that walks owns [x]. *)
let walks x =
  match x with
  | Value.Traced { owner = { state; _ }; _ } -> (
      match Atomic.get state with
      | Representation { walk = Some _; _ } -> true
      | Representation { walk = None; _ } | Live | Returned -> false)
  | Value.Array _ | Value.Shards _ | Value.Handle _ -> false

(* [x], a value of [r], named [name], walked by [w] with [c] and rebuilt at
   [dt]. *)
let walked (c : _ Value.cursor) r name (w : Value.walker) dt x =
  c.visitor.report c.path (case r name (D.name (Prim.dtype x)));
  w.walk ~by:c.visitor.by c dt x

let fixed v p = { Value.path = p; leaf = (fun _ a -> a); visitor = v }

let rewalk v p dt x =
  match x with
  | Value.Traced { owner = { name; state; _ }; _ } -> (
      match Atomic.get state with
      | Representation ({ walk = Some w; _ } as r) ->
          Some (walked (fixed v p) r name w dt x)
      | Representation { walk = None; _ } | Live | Returned -> None)
  | Value.Array _ | Value.Shards _ | Value.Handle _ -> None

(* An array at [c]'s path: a represented value by its walk with [c], any other
   by [c]'s visitor. *)
let array_at (c : _ Value.cursor) x =
  match x with
  | Value.Traced { owner = { name; state; _ }; _ } -> (
      match Atomic.get state with
      | Representation ({ walk = Some w; _ } as r) ->
          walked c r name w (Prim.dtype x) x
      | Representation { walk = None; _ } | Live | Returned ->
          c.visitor.tensor c.path x)
  | Value.Array _ | Value.Shards _ | Value.Handle _ -> c.visitor.tensor c.path x

(* An array at [p], as a description walks it. *)
let array v p x = if walks x then array_at (fixed v p) x else v.tensor p x

(* Walks *)

module Walk = struct
  (* [leaf] takes the cursor, so that a represented value at a position walks
     with the cursor that reached it: a walk makes no cursor of its own. *)
  type ('a, 'b, 'd, 'e) cursor = ('a, 'b, 'd, 'e) Value.cursor = {
    path : Path.t;
    leaf : ('a, 'b, 'd, 'e) cursor -> 'a -> 'b;
    visitor : ('d, 'e) visitor;
  }

  let at c seg = { c with path = Path.add seg c.path }
  let field c name walk x = walk (at c (Field name)) x
  let index c i walk x = walk (at c (Index i)) x
  let leaf c x = c.leaf c x
  let tensor c x = array_at c x
  let path c = c.path

  let int c n =
    c.visitor.report c.path (Int n);
    n

  let case c tag = c.visitor.report c.path (Case tag)

  let option walk c = function
    | None ->
        c.visitor.report c.path (Present false);
        None
    | Some x ->
        c.visitor.report c.path (Present true);
        Some (walk c x)

  let list walk c l =
    c.visitor.report c.path (Length (List.length l));
    let rec go i = function
      | [] -> []
      | x :: rest ->
          let y = walk (at c (Index i)) x in
          y :: go (i + 1) rest
    in
    go 0 l

  (* [outer]'s positions are walked by [inner] at their paths with [c]'s
     visitor, as [nest] walks them. *)
  let under outer inner c x =
    let leaf (c' : _ cursor) y = inner { c with path = c'.path } y in
    outer { path = c.path; leaf; visitor = c.visitor } x

  let structure s c x = s c.visitor c.path x
end

module type S = sig
  type ('a, 'd) t

  val walk : ('a, 'b, 'd, 'e) Walk.cursor -> ('a, 'd) t -> ('b, 'e) t
end

let walk (type a b d e) (module U : S) leaf visitor (x : (a, d) U.t) :
    (b, e) U.t =
  U.walk { Walk.path = Path.root; leaf = (fun _ a -> leaf a); visitor } x

(* [walk] reaches no position, so the leaf is never called. *)
let walk_fixed (walk : 'a 'b. ('a, 'b, 'd, 'e) Walk.cursor -> 's -> 't) visitor
    x =
  walk { Walk.path = Path.root; leaf = (fun _ x -> x); visitor } x

(* Structures *)

(* Each position walked by [s] at its path, the function made once. *)
let nest (type s d) (module U : S) (s : (s, d) t) : ((s, d) U.t, d) t =
  let leaf (c : _ Walk.cursor) x = s c.visitor c.path x in
  fun visitor path x -> U.walk { Walk.path; leaf; visitor } x

let tensor = array
let unit _ _ () = ()

(* Each position an array: a represented one walks with the cursor at it. *)
let instantiate (type v s d) (module U : S) : (((v, s, d) Value.t, d) U.t, d) t
    =
 fun visitor path x -> U.walk { Walk.path; leaf = array_at; visitor } x

let v (walk : 'a 'b. ('a, 'b, 'd, 'd) Walk.cursor -> 's -> 's) visitor path x =
  walk { Walk.path; leaf = (fun _ x -> x); visitor } x

(* Combinators are walks, so that each kind of part is walked in one place:
   [Walk]. Each part's walk is a function made with the description, so that a
   walk makes none. *)
let pair a b =
  let a c x = Walk.structure a c x and b c x = Walk.structure b c x in
  v (fun c (x, y) ->
      let x = Walk.index c 0 a x in
      let y = Walk.index c 1 b y in
      (x, y))

let triple a b c =
  let a k x = Walk.structure a k x and b k x = Walk.structure b k x in
  let c k x = Walk.structure c k x in
  v (fun k (x, y, z) ->
      let x = Walk.index k 0 a x in
      let y = Walk.index k 1 b y in
      let z = Walk.index k 2 c z in
      (x, y, z))

let quad a b c d =
  let a k x = Walk.structure a k x and b k x = Walk.structure b k x in
  let c k x = Walk.structure c k x and d k x = Walk.structure d k x in
  v (fun k (x, y, z, w) ->
      let x = Walk.index k 0 a x in
      let y = Walk.index k 1 b y in
      let z = Walk.index k 2 c z in
      let w = Walk.index k 3 d w in
      (x, y, z, w))

let option a =
  let a c x = Walk.structure a c x in
  v (fun c x -> Walk.option a c x)

let list a =
  let a c x = Walk.structure a c x in
  v (fun c l -> Walk.list a c l)

(* Visits and skeletons *)

let pp_report ppf = function
  | Int n -> Format.fprintf ppf "int %d" n
  | Case tag -> Format.fprintf ppf "case %S" tag
  | Present true -> Format.pp_print_string ppf "Some"
  | Present false -> Format.pp_print_string ppf "None"
  | Length n -> Format.fprintf ppf "length %d" n

let pp_what ppf = function
  | Leaf _ -> Format.pp_print_string ppf "a leaf"
  | Report (_, r) -> pp_report ppf r

let path_of = function Leaf p | Report (p, _) -> p

let pp_path ppf = function
  | [] -> Format.pp_print_string ppf "the root"
  | p -> Path.pp ppf p

let pp_visit ppf v = Format.fprintf ppf "%a: %a" pp_path (path_of v) pp_what v

let visit_equal a b =
  match (a, b) with
  | Leaf p, Leaf q -> Path.equal p q
  | Report (p, r), Report (q, r') -> Path.equal p q && r = r'
  | Leaf _, Report _ | Report _, Leaf _ -> false

(* The first visit at which [a] and [b] differ, as [p: x this, y that]: a side
   with no more visits holds [nothing], and a visit at another path names it.
   Paths that print alike print as their steps. *)
let mismatch ~this a ~that b =
  let rec first i =
    if i = Array.length a && i = Array.length b then None
    else if i < Array.length a && i < Array.length b && visit_equal a.(i) b.(i)
    then first (i + 1)
    else Some i
  in
  let at v i = if i < Array.length v then Some v.(i) else None in
  let message x y =
    let px = Option.map path_of x and py = Option.map path_of y in
    let alike =
      match (px, py) with
      | Some p, Some q ->
          (not (Path.equal p q)) && Path.to_string p = Path.to_string q
      | _ -> false
    in
    let pp_p ppf p = if alike then Path.pp_steps ppf p else pp_path ppf p in
    let pp_side ppf = function
      | None -> Format.pp_print_string ppf "nothing"
      | Some v -> pp_what ppf v
    in
    let pp_elsewhere ppf () =
      match (px, py) with
      | Some p, Some q when not (Path.equal p q) ->
          Format.fprintf ppf " at %a" pp_p q
      | _ -> ()
    in
    Format.asprintf "%a: %a %s, %a%a %s" pp_p
      (Option.get (if Option.is_some px then px else py))
      pp_side x this pp_side y pp_elsewhere () that
  in
  Option.map (fun i -> message (at a i) (at b i)) (first 0)

module Skeleton = struct
  type t = visit array

  let equal a b =
    Array.length a = Array.length b && Array.for_all2 visit_equal a b

  let hash_seg = function Path.Field s -> Hashtbl.hash s | Index i -> i

  let hash_visit = function
    | Leaf p -> List.fold_left (fun h s -> (h * 31) + hash_seg s) 1 p
    | Report (p, r) ->
        List.fold_left (fun h s -> (h * 31) + hash_seg s) (Hashtbl.hash r) p

  let hash k = Array.fold_left (fun h v -> (h * 65599) + hash_visit v) 0 k
  let diff ~this a ~that b = mismatch ~this a ~that b
end

(* Derived *)

type 'd packed = P : ('v, 's, 'd) Value.t -> 'd packed

let recorder ~by visits =
  {
    by;
    tensor =
      (fun p x ->
        visits := Leaf p :: !visits;
        x);
    report = (fun p r -> visits := Report (p, r) :: !visits);
  }

let visits_by ~by s x =
  let vs = ref [] in
  ignore (s (recorder ~by vs) Path.root x);
  List.rev !vs

let visits s x = visits_by ~by:"Nx.Ptree.visits" s x

type 'd flattened = {
  mutable leaves : 'd packed list;
  mutable visits : visit list;
}

let flatten_by ~by s x =
  let f = { leaves = []; visits = [] } in
  let v =
    {
      by;
      tensor =
        (fun p x ->
          f.leaves <- P x :: f.leaves;
          f.visits <- Leaf p :: f.visits;
          x);
      report = (fun p r -> f.visits <- Report (p, r) :: f.visits);
    }
  in
  ignore (s v Path.root x);
  (List.rev f.leaves, Array.of_list (List.rev f.visits))

let flatten s x = flatten_by ~by:"Nx.Ptree.flatten" s x

(* The skeletons first, then the arrays, path by path. *)
let same_leaves ~by s ~this x ~that y =
  let xs, k = flatten_by ~by s x and ys, k' = flatten_by ~by s y in
  (match Skeleton.diff ~this k ~that k' with
  | Some m -> invalid_argf "%s: %s" by m
  | None -> ());
  let paths =
    List.filter_map
      (function Leaf p -> Some p | Report _ -> None)
      (Array.to_list k)
  in
  let same p (P x, P y) =
    let dx = Prim.dtype x and dy = Prim.dtype y in
    if not (D.equal dx dy) then
      invalid_argf "%s: %a: %s %s, %s %s" by pp_path p (D.name dx) this
        (D.name dy) that;
    let sx = Prim.shape x and sy = Prim.shape y in
    if sx <> sy then
      invalid_argf "%s: %a: shape %a %s, %a %s" by pp_path p Prim.pp_shape sx
        this Prim.pp_shape sy that
  in
  List.iter2 same paths (List.combine xs ys)

let skeleton ~by s x = Array.of_list (visits_by ~by s x)

let map_by ~by s
    (f : 'v 'r. Path.t -> ('v, 'r, 'd) Value.t -> ('v, 'r, 'd) Value.t) x =
  s { by; tensor = f; report = unreported } Path.root x

let map s (f : 'v 'r. Path.t -> ('v, 'r, 'd) Value.t -> ('v, 'r, 'd) Value.t) x
    =
  map_by ~by:"Nx.Ptree.map" s f x

let fold_by ~by s (f : 'v 'r. Path.t -> ('v, 'r, 'd) Value.t -> 'acc -> 'acc) x
    acc =
  let acc = ref acc in
  let tensor p x =
    acc := f p x !acc;
    x
  in
  ignore (s { by; tensor; report = unreported } Path.root x);
  !acc

let fold s (f : 'v 'r. Path.t -> ('v, 'r, 'd) Value.t -> 'acc -> 'acc) x acc =
  fold_by ~by:"Nx.Ptree.fold" s f x acc

let twice ~by = invalid_argf "%s: the structure walks one value two ways" by

let differ ~by a b =
  match mismatch ~this:"in the first value" a ~that:"in the second" b with
  | Some m -> invalid_argf "%s: %s" by m
  | None -> ()

let zip (type d) ~by (s : (_, d) t)
    (f :
      'v 'r.
      Path.t ->
      ('v, 'r, d) Value.t ->
      ('v, 'r, d) Value.t ->
      ('v, 'r, d) Value.t) x y =
  let ys, ky = flatten_by ~by s y in
  differ ~by (skeleton ~by s x) ky;
  let ys = ref ys in
  let tensor : type v r. Path.t -> (v, r, d) Value.t -> (v, r, d) Value.t =
   fun p a ->
    match !ys with
    | [] -> twice ~by
    | P b :: rest -> (
        ys := rest;
        match D.equal_witness (Prim.dtype a) (Prim.dtype b) with
        | Some Equal -> f p a b
        | None ->
            invalid_argf "%s: %a: %s in the first value, %s in the second" by
              pp_path p
              (D.name (Prim.dtype a))
              (D.name (Prim.dtype b)))
  in
  let z = s { by; tensor; report = unreported } Path.root x in
  if not (List.is_empty !ys) then twice ~by;
  z

let map2 s
    (f :
      'v 'r.
      Path.t ->
      ('v, 'r, 'd) Value.t ->
      ('v, 'r, 'd) Value.t ->
      ('v, 'r, 'd) Value.t) x y =
  zip ~by:"Nx.Ptree.map2" s f x y

let rebuild (type d) (s : (_, d) t) ~like xs =
  let by = "Nx.Ptree.rebuild" in
  let given = List.length xs in
  let rest = ref xs and used = ref 0 in
  let tensor : type v r. Path.t -> (v, r, d) Value.t -> (v, r, d) Value.t =
   fun p a ->
    match !rest with
    | [] -> invalid_argf "%s: %d arrays, none for %a" by given pp_path p
    | P b :: tl -> (
        rest := tl;
        incr used;
        match D.equal_witness (Prim.dtype a) (Prim.dtype b) with
        | Some Equal -> b
        | None ->
            invalid_argf "%s: %a: %s in the value, %s given" by pp_path p
              (D.name (Prim.dtype a))
              (D.name (Prim.dtype b)))
  in
  let x = s { by; tensor; report = unreported } Path.root like in
  if not (List.is_empty !rest) then
    invalid_argf "%s: %d arrays for a value of %d" by given !used;
  x

(* Payloads *)

module Payload = struct
  let map (type a b d) (module U : S) (f : Path.t -> a -> b) (x : (a, d) U.t) :
      (b, d) U.t =
    U.walk
      {
        Walk.path = Path.root;
        leaf = (fun c a -> f c.Walk.path a);
        visitor = kept ~by:"Nx.Ptree.Payload.map";
      }
      x

  let fold (type a d acc) (module U : S) (f : Path.t -> a -> acc -> acc)
      (x : (a, d) U.t) (acc : acc) =
    let acc = ref acc in
    let leaf (c : _ Walk.cursor) a =
      acc := f c.path a !acc;
      a
    in
    let visitor = kept ~by:"Nx.Ptree.Payload.fold" in
    ignore (U.walk { Walk.path = Path.root; leaf; visitor } x);
    !acc

  (* A value's payloads and its visits without its fixed arrays. *)
  let record (type a d) ~by (module U : S) (x : (a, d) U.t) =
    let payloads = ref [] and vs = ref [] in
    let leaf (c : _ Walk.cursor) a =
      payloads := a :: !payloads;
      vs := Leaf c.path :: !vs;
      a
    in
    let visitor =
      { (kept ~by) with report = (fun p r -> vs := Report (p, r) :: !vs) }
    in
    ignore (U.walk { Walk.path = Path.root; leaf; visitor } x);
    (List.rev !payloads, Array.of_list (List.rev !vs))

  let map2 (type a b c d) (module U : S) (f : Path.t -> a -> b -> c)
      (x : (a, d) U.t) (y : (b, d) U.t) : (c, d) U.t =
    let by = "Nx.Ptree.Payload.map2" in
    let ys, ky = record ~by (module U) y in
    differ ~by (snd (record ~by (module U) x)) ky;
    let ys = ref ys in
    let leaf (c : _ Walk.cursor) a =
      match !ys with
      | [] -> twice ~by
      | b :: rest ->
          ys := rest;
          f c.path a b
    in
    let z = U.walk { Walk.path = Path.root; leaf; visitor = kept ~by } x in
    if not (List.is_empty !ys) then twice ~by;
    z
end

(* Signatures *)

type (_, 'd) fn =
  | Returns : ('a, 'd) t -> ('a, 'd) fn
  | Arg : ('a, 'd) t * ('b, 'd) fn -> ('a -> 'b, 'd) fn

let ( @-> ) a f = Arg (a, f)
let returns a = Returns a
