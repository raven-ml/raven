(* Patterns, pattern matchers and rewriting. *)

open Windtrap
open Tolk
open Common
module P = Ops.Upat
module Pm = Ops.Pattern_matcher

let str pp x = Format.asprintf "%a" pp x
let sunk u = Some (Ops.sink [ u ])

(* [pm_sink p] wraps the node [p] names ["x"] in a sink. *)
let pm_sink p = Pm.v (fun () -> [ Pm.rule p (fun m -> sunk (m "x")) ])
let rewrite m u = Pm.rewrite m () u

let c1 = Ops.float 1.
and c2 = Ops.float 2.
and c3 = Ops.float 3.

let add x y = Ops.v ~src:[ x; y ] Op.Add

(* A reference matcher

   Patterns drawn as data, built with Upat's constructors, and matched by a
   matcher that tries every way in turn: each alternative of an [any], each
   ordering of a permutation, each naming of a source before the next. A part
   that names nothing gives one naming. An [any] may name the node its
   alternatives match. *)

type pat = Node of node_pat | Any of string option * pat list

and node_pat = {
  ops : Op.t list option;
  dtypes : Dtype.t list option;
  arg : int option;
  name : string option;
  srcs : srcs;
  any_len : bool;
}

and srcs = Leaf | Fixed of pat list | Perm of pat list | Each of pat

let const_arg n = Ops.Const (i n)

let rec built = function
  | Any (None, ps) -> P.any (List.map built ps)
  | Any (Some n, ps) -> P.named n (P.any (List.map built ps))
  | Node n ->
      let src, perm, each =
        match n.srcs with
        | Leaf -> (None, None, None)
        | Fixed ps -> (Some (List.map built ps), None, None)
        | Perm ps -> (None, Some (List.map built ps), None)
        | Each p -> (None, None, Some (built p))
      in
      P.v
        ?op:(Option.map Op.Set.of_list n.ops)
        ?dtype:n.dtypes ?src ?perm ?each ~allow_any_len:n.any_len
        ?arg:(Option.map const_arg n.arg)
        ?name:n.name ()

let rec pp_pat ppf = function
  | Any (name, ps) ->
      Format.fprintf ppf "any%s [%a]"
        (Option.fold ~none:"" ~some:(( ^ ) ":") name)
        pp_pats ps
  | Node n -> (
      let pp_opt pp ppf = function
        | None -> Format.pp_print_string ppf "_"
        | Some x -> pp ppf x
      in
      let pp_list pp ppf l =
        Format.pp_print_list
          ~pp_sep:(fun ppf () -> Format.fprintf ppf "|")
          pp ppf l
      in
      Format.fprintf ppf "%a:%a:%a:%a%s"
        (pp_opt (pp_list Op.pp))
        n.ops
        (pp_opt (pp_list Dtype.pp))
        n.dtypes
        (pp_opt Format.pp_print_int)
        n.arg
        (pp_opt Format.pp_print_string)
        n.name
        (if n.any_len then "..." else "");
      match n.srcs with
      | Leaf -> ()
      | Fixed ps -> Format.fprintf ppf " (%a)" pp_pats ps
      | Perm ps -> Format.fprintf ppf " {%a}" pp_pats ps
      | Each p -> Format.fprintf ppf " each (%a)" pp_pat p)

and pp_pats ppf ps =
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
    pp_pat ppf ps

let rec names = function
  | Any (name, ps) -> Option.to_list name @ List.concat_map names ps
  | Node n -> (
      Option.to_list n.name
      @
      match n.srcs with
      | Leaf -> []
      | Fixed ps | Perm ps -> List.concat_map names ps
      | Each p -> names p)

let distinct_names p = List.sort_uniq String.compare (names p)

let rec permutations = function
  | [] -> [ [] ]
  | l ->
      List.concat
        (List.mapi
           (fun k x ->
             List.map
               (fun rest -> x :: rest)
               (permutations (List.filteri (fun j _ -> j <> k) l)))
           l)

let fits n u =
  (match n.ops with None -> true | Some os -> List.mem (Ops.op u) os)
  && (match n.dtypes with
    | None -> true
    | Some dts -> List.exists (Dtype.equal (Ops.dtype u)) dts)
  && (match n.arg with
    | None -> true
    | Some c -> Ops.equal_arg (const_arg c) (Ops.arg u))
  &&
  let len = List.length (Ops.src u) in
  match n.srcs with
  | Leaf | Each _ -> true
  | Fixed ps | Perm ps ->
      if n.any_len then len >= List.length ps else len = List.length ps

(* [store], in the order of binding, with [u] named [name]. *)
let bind name u store =
  match name with
  | None -> Some store
  | Some n -> (
      match List.assoc_opt n store with
      | Some v -> if v == u then Some store else None
      | None -> Some (store @ [ (n, u) ]))

let rec namings p u store =
  if names p = [] then if ways p u store = [] then [] else [ store ]
  else ways p u store

and ways p u store =
  match p with
  | Any (name, ps) -> (
      match bind name u store with
      | None -> []
      | Some store -> List.concat_map (fun p -> namings p u store) ps)
  | Node n -> (
      if not (fits n u) then []
      else
        match bind n.name u store with
        | None -> []
        | Some store -> (
            let srcs = Ops.src u in
            match n.srcs with
            | Leaf -> [ store ]
            | Fixed ps -> in_order ps srcs [ store ]
            | Perm ps ->
                List.concat_map
                  (fun ps -> in_order ps srcs [ store ])
                  (permutations ps)
            | Each p ->
                List.fold_left
                  (fun stores s ->
                    List.concat_map (fun st -> namings p s st) stores)
                  [ store ] srcs))

and in_order ps srcs stores =
  match (ps, srcs) with
  | p :: ps, s :: srcs ->
      in_order ps srcs (List.concat_map (fun st -> namings p s st) stores)
  | _ -> stores

(* Whether a rule of [p] is tried on [u]: [u] is of an operation of [p], and has
   a source of each operation a source pattern requires alone. *)
let tried p u =
  match p with
  | Any _ -> false
  | Node n ->
      let required = function
        | Node { ops = Some [ o ]; _ } -> [ o ]
        | Node _ | Any _ -> []
      in
      let firsts =
        match n.srcs with
        | Leaf -> []
        | Fixed ps | Perm ps -> ps
        | Each p -> [ p ]
      in
      (match n.ops with Some os -> List.mem (Ops.op u) os | None -> false)
      && List.for_all
           (fun o -> List.exists (fun s -> Ops.op s = o) (Ops.src u))
           (List.concat_map required firsts)

(* Generators *)

let leaves =
  let a = var "a" 0 10 and b = var "b" 0 10 in
  [ a; b; Ops.int ~dtype:Int32 0; Ops.int ~dtype:Int32 1 ]

let rec node_gen depth =
  let open Gen in
  let leaf = of_list ~pp:Ops.pp leaves in
  if depth = 0 then leaf
  else
    let sub = node_gen (depth - 1) in
    let binary o =
      let+ x = sub and+ y = sub in
      Ops.v ~src:[ x; y ] o
    in
    frequency
      [
        (2, leaf);
        (2, binary Op.Add);
        (2, binary Op.Mul);
        ( 1,
          let+ x = sub in
          Ops.v ~src:[ x ] ~arg:(Dtype Float32) Op.Cast );
        ( 1,
          let+ xs = list ~size:(int_range 1 3) sub in
          Ops.v ~src:xs Op.Stack );
      ]

let ops_gen ~root =
  let var_op = Ops.op (List.hd leaves) in
  Gen.of_list
    ((if root then [] else [ None; None ])
    @ [
        Some [ Op.Add ];
        Some [ Op.Mul ];
        Some [ Op.Add; Op.Mul ];
        Some [ Op.Const ];
        Some [ Op.Cast; Op.Stack ];
        Some [ var_op ];
      ])

let rec pat_gen ~root depth =
  let open Gen in
  let node srcs =
    let+ ops = ops_gen ~root
    and+ dtypes =
      of_list
        [ None; None; None; Some [ Dtype.Int32 ]; Some [ Float32; Int32 ] ]
    and+ arg = of_list [ None; None; None; None; Some 0; Some 1 ]
    and+ name = of_list [ None; None; Some "x"; Some "y" ]
    and+ srcs = srcs
    and+ any_len = of_list [ false; false; true ] in
    Node { ops; dtypes; arg; name; srcs; any_len }
  in
  if depth = 0 then node (constant Leaf)
  else
    let sub = pat_gen ~root:false (depth - 1) in
    let srcs =
      frequency
        [
          (1, constant Leaf);
          (2, map (fun ps -> Fixed ps) (list ~size:(int_range 0 3) sub));
          (2, map (fun ps -> Perm ps) (list ~size:(int_range 2 3) sub));
          (1, map (fun p -> Each p) sub);
        ]
    in
    let any =
      let+ name = of_list [ None; None; Some "x" ]
      and+ ps = list ~size:(int_range 1 3) sub in
      Any (name, ps)
    in
    if root then node srcs else frequency [ (4, node srcs); (1, any) ]

let rec all = function
  | [] -> Gen.constant []
  | g :: gs ->
      let open Gen in
      let+ x = g and+ xs = all gs in
      x :: xs

(* A pattern drawn from [u]'s structure, which matches [u] unless one of its
   names is given two nodes, or it ends in a part drawn regardless of [u]. *)
let rec derived ~root depth u =
  let open Gen in
  let srcs = Ops.src u in
  let n = List.length srcs in
  let derived_srcs = all (List.map (derived ~root:false (depth - 1)) srcs) in
  let fixed =
    let+ ps = derived_srcs and+ dropped = int_range 0 (min n 1) in
    (Fixed (List.filteri (fun k _ -> k < n - dropped) ps), dropped > 0)
  in
  let srcs =
    if depth = 0 then constant (Leaf, false)
    else
      frequency
        ([ (1, constant (Leaf, false)); (2, fixed) ]
        @ (if n >= 2 then [ (3, map (fun ps -> (Perm ps, false)) derived_srcs) ]
           else [])
        @
        match srcs with
        | s :: _ ->
            [
              ( 2,
                map
                  (fun p -> (Each p, false))
                  (derived ~root:false (depth - 1) s) );
            ]
        | [] -> [])
  in
  let consts =
    List.filter (fun k -> Ops.equal_arg (const_arg k) (Ops.arg u)) [ 0; 1 ]
  in
  let node =
    let+ ops =
      of_list
        ((if root then [] else [ None; None ])
        @ [ Some [ Ops.op u ]; Some [ Op.Mul; Ops.op u ] ])
    and+ dtypes =
      of_list [ None; Some [ Ops.dtype u ]; Some [ Float32; Ops.dtype u ] ]
    and+ arg = of_list (None :: List.map Option.some consts)
    and+ name = of_list [ None; None; None; Some "x"; Some "y"; Some "z" ]
    and+ srcs, any_len = srcs in
    Node { ops; dtypes; arg; name; srcs; any_len }
  in
  if root then node
  else
    frequency
      [
        (6, node);
        ( 1,
          let+ p = node
          and+ q = pat_gen ~root:false 1
          and+ name = of_list [ None; None; Some "x" ] in
          Any (name, [ q; p ]) );
        (1, pat_gen ~root:false 1);
      ]

let case_gen =
  let open Gen in
  let random =
    let* depth = int_range 0 2 in
    pair (pat_gen ~root:true depth) (node_gen 2)
  in
  let matching =
    let* u = node_gen 2 and+ depth = int_range 1 3 in
    let+ p = derived ~root:true depth u in
    (p, u)
  in
  with_pp
    (fun ppf (p, u) -> Format.fprintf ppf "%a@ on@ %a" pp_pat p Ops.pp u)
    (frequency [ (1, random); (3, matching) ])

let rec repeats_names_in_ways = function
  | Any (_, ps) -> List.exists repeats_names_in_ways ps
  | Node n -> (
      match n.srcs with
      | Leaf -> false
      | Fixed ps | Perm ps -> List.exists repeats_names_in_ways ps
      | Each q -> (names q <> [] && several_ways q) || repeats_names_in_ways q)

and several_ways = function
  | Any _ -> true
  | Node n -> (
      match n.srcs with
      | Perm (_ :: _ :: _) -> true
      | Leaf | Perm _ -> false
      | Fixed ps -> List.exists several_ways ps
      | Each q -> several_ways q)

let rec names_an_any = function
  | Any (Some _, _) -> true
  | Any (None, ps) -> List.exists names_an_any ps
  | Node n -> (
      match n.srcs with
      | Leaf -> false
      | Fixed ps | Perm ps -> List.exists names_an_any ps
      | Each q -> names_an_any q)

let cover_case p expected =
  cover "no naming" (expected = []);
  cover "a named any that matches" (expected <> [] && names_an_any p);
  cover "several namings" (List.length expected > 1);
  cover "a name used twice"
    (expected <> [] && List.length (names p) > List.length (distinct_names p));
  cover "a repeated pattern that names in several ways"
    (expected <> [] && repeats_names_in_ways p)

(* A naming as the node it gives each name of [p], or none. *)
let viewed p m =
  List.map
    (fun n -> (n, try Some (m n) with Invalid_argument _ -> None))
    (distinct_names p)

let view p store =
  List.map (fun n -> (n, List.assoc_opt n store)) (distinct_names p)

let naming = list (pair string (option uop))

(* Cases the generators reach rarely: a name a repeat binds on each source that
   a nested repeat over no sources leaves to a later path, a repeat over no
   sources, a name used inside and outside a repeat, more orderings than a rule
   enumerates as alternatives, a repeat whose first source does not match, and
   patterns of no type and of no alternatives. *)
let reference_examples =
  let n ?ops ?dtypes ?name ?(srcs = Leaf) () =
    Node { ops; dtypes; arg = None; name; srcs; any_len = false }
  in
  let x = n ~name:"x" () and y = n ~name:"y" () and z = n ~name:"z" () in
  let a = List.nth leaves 0
  and b = List.nth leaves 1
  and c0 = List.nth leaves 2
  and c1 = List.nth leaves 3 in
  let stack srcs = Ops.v ~src:srcs Op.Stack in
  let add u v = Ops.v ~src:[ u; v ] Op.Add in
  (* A variable's one source is a stack of no sources. *)
  let empty = Ops.nth a 0 in
  let var_of_empty_each =
    n
      ~ops:[ Ops.op a ]
      ~srcs:(Fixed [ n ~ops:[ Op.Stack ] ~srcs:(Each x) () ])
      ()
  in
  let first_later =
    n ~ops:[ Op.Stack ]
      ~srcs:(Each (n ~ops:[ Op.Add ] ~srcs:(Fixed [ var_of_empty_each; x ]) ()))
      ()
  in
  let inside_outside =
    n ~ops:[ Op.Add ]
      ~srcs:(Fixed [ n ~ops:[ Op.Stack ] ~srcs:(Each x) (); x ])
      ()
  in
  let orderings =
    n ~ops:[ Op.Stack ]
      ~srcs:(Perm [ Any (None, [ x; y ]); Any (None, [ y; z ]); z ])
      ()
  in
  let sums =
    n ~ops:[ Op.Stack ]
      ~srcs:(Each (n ~ops:[ Op.Add ] ~srcs:(Fixed [ x; n () ]) ()))
      ()
  in
  let nothing = Any (None, []) in
  [
    (first_later, stack [ add a c0; add b c1 ]);
    (first_later, stack [ add a c0; add b c0 ]);
    (n ~ops:[ Op.Stack ] ~srcs:(Each x) (), empty);
    (inside_outside, add (stack [ a; a ]) a);
    (inside_outside, add (stack [ a; a ]) b);
    (orderings, stack [ a; b; c0 ]);
    (orderings, stack [ a; a; a ]);
    (sums, stack [ c0; add a c0 ]);
    (sums, stack [ add a c0; add a c1 ]);
    (n ~ops:[ Op.Stack ] ~dtypes:[] (), empty);
    (n ~ops:[ Op.Stack ] ~srcs:(Fixed [ nothing ]) (), stack [ a ]);
    (n ~ops:[ Op.Stack ] ~srcs:(Each nothing) (), empty);
  ]

(* Elementwise patterns: each builds the pattern of the node its operation
   builds, and names the operands. *)
let alu_pairs =
  Ops.
    [
      ("add", P.add, add, Dtype.Int32);
      ("sub", P.sub, sub, Int32);
      ("mul", P.mul, mul, Int32);
      ("floor division", P.div ~rounding:`Floor, div ~rounding:`Floor, Int32);
      ("truncated division", P.div ~rounding:`Trunc, div ~rounding:`Trunc, Int32);
      ( "true division of floats",
        P.div ?rounding:None,
        div ?rounding:None,
        Float32 );
      ( "floor division of floats",
        P.div ~rounding:`Floor,
        div ~rounding:`Floor,
        Float32 );
      ("mod_", P.mod_, mod_, Int32);
      ("fmod", P.fmod, fmod, Int32);
      ("fmod of floats", P.fmod, fmod, Float32);
      ("pow", P.pow, pow, Float32);
      ("lt", P.lt, lt, Int32);
      ("gt", P.gt, gt, Int32);
      ("le", P.le, le, Int32);
      ("ge", P.ge, ge, Int32);
      ("ne", P.ne, ne, Int32);
      ("eq", P.eq, eq, Int32);
      ("bitwise_and", P.bitwise_and, bitwise_and, Int32);
      ("bitwise_or", P.bitwise_or, bitwise_or, Int32);
      ("bitwise_xor", P.bitwise_xor, bitwise_xor, Int32);
      ("shl", P.shl, shl, Int32);
      ("shr", P.shr, shr, Int32);
      ("maximum", P.maximum, maximum, Int32);
      ("minimum", P.minimum, minimum, Int32);
      ("minimum of floats", P.minimum, minimum, Float32);
    ]

let alu_unary =
  Ops.
    [
      ("neg", P.neg, neg, Dtype.Int32);
      ("neg of a boolean", P.neg, neg, Bool);
      ("logical_not", P.logical_not, logical_not, Int32);
      ("bitwise_not", P.bitwise_not, bitwise_not, Int32);
      ("bitwise_not of an unsigned", P.bitwise_not, bitwise_not, Uint8);
      ("reciprocal", P.reciprocal, reciprocal, Float32);
      ("trunc", P.trunc, trunc, Float32);
      ("floor", P.floor, floor, Float32);
      ("sqrt", P.sqrt, sqrt, Float32);
      ("exp2", P.exp2, exp2, Float32);
      ("log2", P.log2, log2, Float32);
    ]

let operand dt name =
  if Dtype.is_float dt then fvar ~dtype:dt name
  else if Dtype.is_bool dt then flag name
  else var ~dtype:dt name 0 10

(* Patterns *)

(* [matched rows] is the names of the rows whose pattern matches their node. *)
let matched rows =
  List.filter_map
    (fun (what, p, u) -> if P.match_ p u <> [] then Some what else None)
    rows

(* [named_by p u] is [match_ p u], each naming sorted by name: the .mli orders
   the namings, not the names within one. *)
let named_by p u =
  let by_name = List.sort (fun (n, _) (n', _) -> String.compare n n') in
  List.map by_name (P.match_ p u)

let namings_w = list (list (pair string uop))

let upat =
  group "Upat"
    [
      test "matches a constant of a type" (fun () ->
          let m = pm_sink (P.op ~name:"x" ~dtype:[ Weak_float ] Op.Const) in
          equal (option uop) (sunk (Ops.float 1.)) (rewrite m (Ops.float 1.));
          equal (option uop) None (rewrite m (Ops.int 1)));
      test "matches an operation, and no other" (fun () ->
          let m = pm_sink (P.op ~name:"x" Op.Const) in
          equal (option uop) (sunk c1) (rewrite m c1);
          equal (option uop) None (rewrite m (add c1 c1)));
      test "matches any operation of a set" (fun () ->
          let m =
            pm_sink (P.v ~op:(Op.Set.of_list [ Const; Cast ]) ~name:"x" ())
          in
          let f = Ops.bool false in
          let cast = Ops.v ~src:[ f ] ~arg:(Dtype Int32) Op.Cast in
          equal (option uop) (sunk f) (rewrite m f);
          equal (option uop) (sunk cast) (rewrite m cast);
          equal (option uop) None (rewrite m (add c3 c3)));
      test "matches an argument as a number: 0, 0.0 and false are equal"
        (fun () ->
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule
                    (P.op ~arg:(Const (i 0)) ~name:"x" Op.Const)
                    (fun m -> sunk (m "x"));
                  Pm.rule (P.op ~name:"x" Op.Max) (fun m -> sunk (m "x"));
                ])
          in
          let zero = Ops.float 0. in
          equal (option uop) (sunk zero) (rewrite m zero);
          equal (option uop)
            (sunk (Ops.float (-0.)))
            (rewrite m (Ops.float (-0.)));
          equal (option uop)
            (sunk (Ops.bool false))
            (rewrite m (Ops.bool false));
          let max = Ops.v ~src:[ zero; zero ] Op.Max in
          equal (option uop) (sunk max) (rewrite m max);
          equal (option uop) None (rewrite m (Ops.v ~src:[ zero; zero ] Op.Mul));
          equal (option uop) None (rewrite m (Ops.int (-1))));
      test "matches integers and floats exactly" (fun () ->
          let exact = `Int (Bigint.of_string "9007199254740992")
          and next = `Int (Bigint.of_string "9007199254740993") in
          let rounded = Ops.float 9007199254740992. in
          equal (list string)
            [ "2^53 against the float 2^53"; "1 against true" ]
            (matched
               [
                 ("2^53 against the float 2^53", P.const exact, rounded);
                 ("2^53 + 1 against the float 2^53", P.const next, rounded);
                 ( "the float 2^53 against 2^53 + 1",
                   P.const (f 9007199254740992.),
                   Ops.const next );
                 ("1 against true", P.const (i 1), Ops.bool true);
                 ("1 against 1.5", P.const (i 1), Ops.float 1.5);
                 ( "2^53 against infinity",
                   P.const exact,
                   Ops.float Float.infinity );
               ]));
      test "a NaN argument matches no other constant" (fun () ->
          equal (list string) []
            (matched
               [
                 ( "NaN against 1.",
                   P.op ~arg:(Const (f Float.nan)) Op.Const,
                   Ops.float 1. );
                 ( "1. against NaN",
                   P.op ~arg:(Const (f 1.)) Op.Const,
                   Ops.float Float.nan );
               ]));
      test "patterns that differ only in their argument permute" (fun () ->
          let p = P.op ~perm:[ P.const (i 0); P.const (i 1) ] Op.Add in
          equal namings_w [ [] ]
            (named_by p (Ops.v ~src:[ Ops.int 1; Ops.int 0 ] Op.Add)));
      test "a NaN argument matches a NaN constant" (fun () ->
          let m =
            Pm.fold (fun () ->
                [
                  Pm.rule
                    (P.op ~arg:(Const (f Float.nan)) Op.Const)
                    (fun _ -> Some true);
                ])
          in
          equal (option bool) (Some true)
            (Pm.rewrite m () (Ops.float Float.nan)));
      test "the sources of a rule filter it" (fun () ->
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule
                    (P.op ~name:"x"
                       ~perm:
                         [
                           P.op ~name:"c" Op.Const;
                           P.op ~arg:(Const (i 2)) Op.Const;
                         ]
                       Op.Mul)
                    (fun m ->
                      match Ops.value (m "c") with
                      | `Int n when Bigint.equal (Bigint.abs n) Bigint.one ->
                          sunk (m "x")
                      | _ -> None);
                ])
          in
          let mul a b = Ops.v ~src:[ Ops.int a; Ops.int b ] Op.Mul in
          let fired (a, b) = rewrite m (mul a b) <> None in
          equal
            (list (pair int int))
            [ (1, 2); (-1, 2); (2, 1); (2, -1) ]
            (List.filter fired [ (1, 2); (2, 2); (-1, 2); (2, 1); (2, -1) ]));
      test "a name used twice matches one node" (fun () ->
          let p =
            P.v ~op:Op.Set.alu ~name:"x"
              ~src:[ P.op ~name:"y" Op.Const; P.op ~name:"y" Op.Const ]
              ()
          in
          equal (list string)
            [ "1. + 1."; "1. + another 1." ]
            (matched
               [
                 ("1. + 1.", p, add c1 c1);
                 ("1. + another 1.", p, add c1 (Ops.float 1.));
                 ("1. + 2.", p, add c1 c2);
               ]));
      test "matches a type among several" (fun () ->
          let m =
            pm_sink (P.op ~name:"x" ~dtype:[ Float32; Float64 ] Op.Cast)
          in
          let cast dt = Ops.cast (Ops.float 1.) dt in
          equal (option uop) (sunk (cast Float32)) (rewrite m (cast Float32));
          equal (option uop) (sunk (cast Float64)) (rewrite m (cast Float64));
          equal (option uop) None (rewrite m (cast Float16));
          equal (option uop) None (rewrite m (Ops.int ~dtype:Int32 1)));
      test "src matches the sources in order, and exactly as many" (fun () ->
          let m =
            pm_sink
              (P.v ~op:Op.Set.alu ~name:"x"
                 ~src:[ P.op Op.Const; P.op Op.Const ]
                 ())
          in
          let s = add c1 c2 in
          equal (option uop) (sunk s) (rewrite m s);
          equal (option uop) None (rewrite m c2);
          equal (option uop) None
            (rewrite m (Ops.v ~src:[ c1; c2; c3 ] Op.Mulacc)));
      test "perm matches the sources in any order" (fun () ->
          let m =
            pm_sink
              (P.v ~op:Op.Set.alu ~name:"x"
                 ~perm:[ P.op Op.Const; P.v ~op:Op.Set.alu () ]
                 ())
          in
          let s3 = add c1 c2 in
          let s4 = add s3 c2 and s5 = add c2 s3 in
          equal (option uop) None (rewrite m s3);
          equal (option uop) (sunk s4) (rewrite m s4);
          equal (option uop) (sunk s5) (rewrite m s5);
          equal (option uop) None (rewrite m (add s3 s4)));
      test "each matches every source" (fun () ->
          let m =
            pm_sink (P.v ~op:Op.Set.alu ~name:"x" ~each:(P.op Op.Const) ())
          in
          let s = add c1 c2 in
          equal (option uop) (sunk s) (rewrite m s);
          equal (option uop) None (rewrite m (add c2 s)));
      test "allow_any_len takes more sources, never fewer" (fun () ->
          let m =
            pm_sink
              (P.op ~name:"x"
                 ~src:[ P.op Op.Const ]
                 ~allow_any_len:true Op.Mulacc)
          in
          let s = Ops.v ~src:[ c1; c2; c3 ] Op.Mulacc in
          equal (option uop) None (rewrite m (Ops.v ~src:[ c1 ] Op.Exp2));
          equal (option uop) None (rewrite m (add c1 c2));
          equal (option uop) (sunk s) (rewrite m s);
          let noop = Ops.v Op.Noop in
          let p =
            P.op ~src:[ P.op Op.Noop; P.op Op.Noop ] ~allow_any_len:true Op.Noop
          in
          equal (list string)
            [ "three sources"; "two sources" ]
            (matched
               [
                 ("three sources", p, Ops.v ~src:[ noop; noop; noop ] Op.Noop);
                 ("two sources", p, Ops.v ~src:[ noop; noop ] Op.Noop);
                 ("one source", p, Ops.v ~src:[ noop ] Op.Noop);
               ]));
      test "permutations nest" (fun () ->
          let p =
            P.v ~op:Op.Set.alu
              ~perm:
                [
                  P.v ~op:Op.Set.alu ~perm:[ P.var "a"; P.var "b" ] ();
                  P.var "b";
                ]
              ()
          in
          equal (list string)
            [ "(1. + 2.) + 1."; "(2. + 1.) + 1." ]
            (matched
               [
                 ("(1. + 2.) + 1.", p, add (add c1 c2) c1);
                 ("(2. + 1.) + 1.", p, add (add c2 c1) c1);
               ]));
      test "any matches through any of its alternatives" (fun () ->
          let v1 = weak_var "a" 0 10 and v2 = weak_var "b" 0 10 in
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule
                    P.(P.var "a" + P.any [ P.var "x"; P.var "y"; P.var "z" ])
                    (fun m ->
                      match m "y" with
                      | y -> sunk Ops.O.(m "a" + y)
                      | exception Invalid_argument _ -> None);
                ])
          in
          equal (option uop) (sunk Ops.O.(v1 + v2)) (rewrite m Ops.O.(v1 + v2)));
      cases "v raises when more than one of src, perm and each is given" ~id:fst
        [
          ("src and perm", fun () -> P.v ~src:[ P.wild ] ~perm:[ P.wild ] ());
          ("src and each", fun () -> P.v ~src:[ P.wild ] ~each:P.wild ());
          ("perm and each", fun () -> P.v ~perm:[ P.wild ] ~each:P.wild ());
        ]
        (fun (_, f) -> rejects f);
      test "early_reject skips a rule unless the sources hold its operations"
        (fun () ->
          let a = var "a" 0 10 in
          let fired = ref 0 in
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule (P.op ~early_reject:[ Op.Mul ] Op.Add) (fun _ ->
                      incr fired;
                      None);
                ])
          in
          equal (option uop) None (rewrite m Ops.O.(a + int 1));
          equal int 0 !fired;
          ignore (rewrite m (Ops.v ~src:[ Ops.O.(a * int 2); a ] Op.Add));
          equal int 1 !fired);
      test "the constructors match what the node constructors build" (fun () ->
          let a = var "a" 0 4 and x = fvar "x" in
          let p = Shape.param ~shape:(ints [ 4 ]) 0 Float32 in
          let idx = Ops.index p [ a ] in
          let r = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
          let rows =
            [
              ("wild", P.wild, a);
              ("var", P.var ~dtype:[ Int32 ] "x", a);
              ("cvar", P.cvar ~arg:(i 1) "c", Ops.int 1);
              ("const", P.const (i 3), Ops.int 3);
              ("named", P.named "n" (P.op Op.Param), a);
              ("or_casted value", P.or_casted (P.op Op.Param), a);
              ("or_casted cast", P.or_casted (P.op Op.Param), Ops.cast a Float32);
              ( "or_bitcasted",
                P.or_bitcasted (P.op Op.Param),
                Ops.bitcast a Uint32 );
              ("f", P.f (P.op Op.Param) Op.Cast, Ops.cast a Float32);
              ( "or_casted named",
                P.or_casted ~name:"c" (P.op Op.Param),
                Ops.cast a Float32 );
              ("or_bitcasted named", P.or_bitcasted ~name:"c" (P.op Op.Param), a);
              ("sink", P.sink [ P.wild; P.wild ], Ops.sink [ a; x ]);
              ("index", P.index (P.op Op.Param) [ P.var "i" ], idx);
              ("load", P.load (P.op Op.Index) [], Ops.load idx []);
              ( "store",
                P.store (P.op Op.Index) [ P.wild ],
                Ops.store idx (Ops.float ~dtype:Float32 1.) );
              ( "reduce",
                P.reduce ~op:Op.Add P.wild [ P.op Op.Range ],
                Ops.reduce x Op.Add [ r ] );
              ( "broadcast",
                P.broadcast (P.const (i 1)),
                Ops.broadcast (Ops.int 1) 3 );
              ( "after",
                P.after (P.op Op.Param) [ P.wild ],
                Ops.after a [ Ops.sink [] ] );
              ( "end_",
                P.end_ P.wild [ P.op Op.Range ],
                Ops.end_ (Ops.sink []) [ r ] );
              ("bitcast", P.bitcast ~dtype:Uint32 P.wild, Ops.bitcast a Uint32);
            ]
          in
          equal (list string)
            (List.map (fun (w, _, _) -> w) rows)
            (matched rows));
      test "a reduce pattern names its operation in the argument" (fun () ->
          let r = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
          let sum = Ops.reduce (fvar "x") Op.Add [ r ] in
          equal (list string) [ "an Add pattern" ]
            (matched
               [
                 ("an Add pattern", P.reduce ~op:Op.Add P.wild [ P.wild ], sum);
                 ("a Mul pattern", P.reduce ~op:Op.Mul P.wild [ P.wild ], sum);
               ]));
      test "cast to the type a pattern requires is the pattern" (fun () ->
          let x = fvar "x" in
          equal (list string) [ "a float32 pattern" ]
            (matched
               [
                 ( "a float32 pattern",
                   P.cast (P.var ~dtype:[ Float32 ] "x") Float32,
                   x );
                 ("a pattern of any type", P.cast (P.var "x") Float32, x);
               ]));
      cases "a binary pattern matches the node its operation builds"
        ~id:(fun (n, _, _, _) -> n)
        alu_pairs
        (fun (_, pattern, node, dt) ->
          let x = operand dt "x" and y = operand dt "y" in
          mem
            (list (pair string uop))
            [ ("x", x); ("y", y) ]
            (named_by
               (pattern (P.var ~dtype:[ dt ] "x") (P.var ~dtype:[ dt ] "y"))
               (node x y)));
      cases "a unary pattern matches the node its operation builds"
        ~id:(fun (n, _, _, _) -> n)
        alu_unary
        (fun (_, pattern, node, dt) ->
          let x = operand dt "x" in
          mem
            (list (pair string uop))
            [ ("x", x) ]
            (named_by (pattern (P.var ~dtype:[ dt ] "x")) (node x)));
      test "a where pattern matches a selection" (fun () ->
          let c = flag "c" and x = var "x" 0 10 and y = var "y" 0 10 in
          equal namings_w
            [ [ ("c", c); ("x", x); ("y", y) ] ]
            (named_by
               (P.where (P.var "c") (P.var "x") (P.var "y"))
               (Ops.where c x y)));
      test "a commutative operation matches its operands in either order"
        (fun () ->
          let x = var "x" 0 10 in
          equal (list string) [ "2 + x"; "x * 2" ]
            (matched
               [
                 ("2 + x", P.(P.var "x" + P.cvar "c"), Ops.O.(int 2 + x));
                 ("x * 2", P.(P.var "x" * P.cvar "c"), Ops.O.(x * int 2));
                 ("2 < x", P.(P.var "x" < P.cvar "c"), Ops.O.(int 2 < x));
               ]));
      test
        "a literal matches a constant of any type, never a typed constant's \
         cast" (fun () ->
          let x = fvar "x" in
          equal (list string)
            [ "x * 2. against 2"; "a + 0 against 0." ]
            (matched
               [
                 ( "x * 2. against 2",
                   P.(P.var "x" * int 2),
                   Ops.O.(x * float 2.) );
                 ( "a + 0 against 0.",
                   P.(P.var "x" + float 0.),
                   Ops.add (var "a" 0 1) (Ops.int 0) );
                 ( "x * 2 against a float32 2.",
                   P.(P.var "x" * int 2),
                   Ops.v ~src:[ x; Ops.float ~dtype:Float32 2. ] Op.Mul );
               ]));
      test "floor division and remainder operators match their operations"
        (fun () ->
          let a = var "a" 0 10 and b = var "b" 1 10 in
          equal (list string)
            [ "// of Div"; "% of Mod" ]
            (matched
               [
                 ( "// of Div",
                   P.(P.var "x" // P.var "y"),
                   Ops.alu a Op.Div [ b ] );
                 ("% of Mod", P.(P.var "x" % P.var "y"), Ops.alu a Op.Mod [ b ]);
                 ( "// of Truncdiv",
                   P.(P.var "x" // P.var "y"),
                   Ops.alu a Op.Truncdiv [ b ] );
               ]));
      test "the pattern operators are the named pattern operations" (fun () ->
          let a = var "a" 0 10 and b = var "b" 1 10 in
          let x = P.var "x" and y = P.var "y" in
          List.iter
            (fun u ->
              List.iter
                (fun (name, operator, named) ->
                  equal ~msg:name namings_w (named_by named u)
                    (named_by operator u))
                [
                  ("+", P.(x + y), P.add x y);
                  ("-", P.(x - y), P.sub x y);
                  ("<", P.(x < y), P.lt x y);
                  ("land", P.(x land y), P.bitwise_and x y);
                ])
            Ops.O.[ a + b; a - b; a < b; a land b; a * b ]);
      test "match_ names the nodes of each way a pattern matches" (fun () ->
          let a = var "a" 0 4 and b = var "b" 0 4 in
          equal namings_w
            [ [ ("x", a); ("y", b) ]; [ ("x", b); ("y", a) ] ]
            (named_by P.(P.var "x" + P.var "y") Ops.O.(a + b));
          equal namings_w [] (named_by (P.op Op.Mul) Ops.O.(a + b)));
      prop "match_ is the namings of a node in the reference's order"
        ~count:2000 ~examples:reference_examples case_gen (fun (p, u) ->
          let expected = namings p u [] in
          cover_case p expected;
          let sorted = List.sort (fun (n, _) (n', _) -> String.compare n n') in
          equal namings_w (List.map sorted expected) (named_by (built p) u));
    ]

(* Pattern matchers *)

(* A matcher whose rules name the call of [rules ()] that made them: each call
   gives a rule that rewrites a parameter to its own node. *)
let calls_made = Atomic.make 0

let numbered_matcher () =
  Pm.v (fun () ->
      let k = Atomic.fetch_and_add calls_made 1 in
      [
        Pm.rule (P.op Op.Param) (fun _ ->
            Some
              (Ops.v ~arg:(String (Printf.sprintf "rules call %d" k)) Op.Noop));
      ])

let rec record results u =
  let l = Atomic.get results in
  if not (Atomic.compare_and_set results l (u :: l)) then record results u

let one_result () = function
  | Ok us ->
      let first = match us with u :: _ -> [ u ] | [] -> [] in
      equal uops (List.concat_map (fun _ -> first) us) us
  | Error e -> raise e

let matchers =
  let a = var "a" 0 10 in
  group "Pattern_matcher"
    [
      test "a naming the pattern does not bind is rejected" (fun () ->
          let m =
            Pm.v (fun () ->
                [ Pm.rule (P.op ~name:"x" Op.Param) (fun m -> Some (m "y")) ])
          in
          rejects (fun () -> rewrite m a));
      test "rule_ctx reads the context" (fun () ->
          let ctx = ref 0 in
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule_ctx (P.op ~src:[] ~name:"x" Op.Noop) (fun ctx m ->
                      incr ctx;
                      Some (Ops.replace ~src:[ Ops.v Op.Noop ] (m "x")));
                ])
          in
          let once = Option.get (Pm.rewrite m ctx (Ops.v Op.Noop)) in
          equal (option uop) None (Pm.rewrite m ctx once);
          equal int 1 !ctx);
      test "v calls its rules on its first rewrite, and keeps them" (fun () ->
          let calls = ref 0 in
          let m =
            Pm.v (fun () ->
                incr calls;
                [ Pm.rule (P.op Op.Param) (fun _ -> Some (Ops.int 1)) ])
          in
          let before = !calls in
          ignore (rewrite m a);
          ignore (rewrite m a);
          equal (pair int int) (0, 1) (before, !calls));
      stateful ~domains:2 "v's rewrites from two domains use one call's rules"
        (let matcher = abstract "m" in
         [
           command "v"
             (Gen.unit @-> makes matcher)
             ignore
             (fun () -> (numbered_matcher (), Atomic.make []));
           command "rewrite"
             (matcher ^-> returns unit)
             ignore
             (fun (m, results) -> record results (Option.get (rewrite m a)));
           command "results"
             (matcher ^-> judges uops)
             one_result
             (fun (_, results) -> Atomic.get results);
         ]);
      test "the first rule that matches and does not decline wins" (fun () ->
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule (P.op Op.Param) (fun _ -> None);
                  Pm.rule (P.op ~name:"x" Op.Param) (fun m -> Some (m "x"));
                  Pm.rule (P.op Op.Param) (fun _ -> Some (Ops.int 1));
                  Pm.rule (P.op Op.Param) (fun _ -> Some (Ops.int 2));
                ])
          in
          equal (option uop) (Some (Ops.int 1)) (rewrite m a));
      test "v's first rewrite raises for a rule whose pattern has no operation"
        (fun () ->
          let m = Pm.v (fun () -> [ Pm.rule P.wild (fun _ -> Some a) ]) in
          rejects (fun () -> Pm.rewrite m () a));
      test "a fold's rule declines by returning nothing" (fun () ->
          let m =
            Pm.fold (fun () ->
                [
                  Pm.rule (P.op Op.Param) (fun _ -> None);
                  Pm.rule (P.op Op.Param) (fun _ -> Some "second");
                ])
          in
          equal (option string) (Some "second") (Pm.rewrite m () a));
      test "a fold's rule that returns its node is a result" (fun () ->
          let m =
            Pm.fold (fun () ->
                [
                  Pm.rule (P.op ~name:"x" Op.Param) (fun m -> Some (m "x"));
                  Pm.rule (P.op Op.Param) (fun _ -> Some (Ops.int 1));
                ])
          in
          equal (option uop) (Some a) (Pm.rewrite m () a));
      test "fold calls its rules on its first rewrite" (fun () ->
          let calls = ref 0 in
          let m =
            Pm.fold (fun () ->
                incr calls;
                [ Pm.rule (P.op Op.Param) (fun _ -> Some ()) ])
          in
          let before = !calls in
          ignore (Pm.rewrite m () a);
          ignore (Pm.rewrite m () a);
          equal (pair int int) (0, 1) (before, !calls));
      test
        "fold's first rewrite raises for a rule whose pattern has no operation"
        (fun () ->
          let m = Pm.fold (fun () -> [ Pm.rule P.wild (fun _ -> Some ()) ]) in
          rejects (fun () -> Pm.rewrite m () a));
      test "append tries the first matcher's rules first" (fun () ->
          let one =
            Pm.v (fun () ->
                [ Pm.rule (P.op Op.Param) (fun _ -> Some (Ops.int 1)) ])
          in
          let two =
            Pm.v (fun () ->
                [ Pm.rule (P.op Op.Param) (fun _ -> Some (Ops.int 2)) ])
          in
          equal (option uop) (Some (Ops.int 1)) (rewrite (Pm.append one two) a);
          equal (option uop) (Some (Ops.int 2)) (rewrite (Pm.append two one) a));
      test "concat tries the matchers' rules in order" (fun () ->
          let one =
            Pm.v (fun () ->
                [ Pm.rule (P.op Op.Param) (fun _ -> Some (Ops.int 1)) ])
          in
          let two =
            Pm.v (fun () ->
                [ Pm.rule (P.op Op.Param) (fun _ -> Some (Ops.int 2)) ])
          in
          let none =
            Pm.v (fun () -> [ Pm.rule (P.op Op.Param) (fun _ -> None) ])
          in
          equal (option uop)
            (Some (Ops.int 2))
            (rewrite (Pm.concat [ none; two; one ]) a);
          equal (option uop) None (rewrite (Pm.concat []) a));
      test "with_ctx joins a matcher without context to one with" (fun () ->
          let plain =
            Pm.v (fun () ->
                [ Pm.rule (P.op Op.Const) (fun _ -> Some (Ops.int 1)) ])
          in
          let reading =
            Pm.v (fun () ->
                [ Pm.rule_ctx (P.op Op.Param) (fun ctx _ -> Some ctx) ])
          in
          let m = Pm.append reading (Pm.with_ctx plain) in
          equal (option uop) (Some (Ops.int 7)) (Pm.rewrite m (Ops.int 7) a);
          equal (option uop)
            (Some (Ops.int 1))
            (Pm.rewrite m (Ops.int 7) (Ops.int 3)));
      test "a rule is given each naming in turn until one gives a result"
        (fun () ->
          let seen = ref [] in
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule
                    P.(P.var "x" + P.cvar "c")
                    (fun m ->
                      seen := (m "x", m "c") :: !seen;
                      None);
                  Pm.rule
                    P.(P.var "x" + P.cvar "c")
                    (fun m -> if m "c" == c2 then Some (m "x") else None);
                ])
          in
          equal (option uop) (Some c3) (rewrite m (add c2 c3));
          equal (list (pair uop uop)) [ (c2, c3); (c3, c2) ] (List.rev !seen));
      test "a part of a pattern that names nothing gives one naming" (fun () ->
          let p = P.(var "x" + (const (`Float 1.) * wild)) in
          let u = add a Ops.O.(c1 * c1) in
          equal namings_w [ [ ("x", a) ] ] (named_by p u);
          let calls = ref 0 in
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule
                    (P.sink
                       [
                         P.broadcast P.(var "x" + var "y");
                         P.(const (`Float 1.) * wild);
                       ])
                    (fun _ ->
                      incr calls;
                      None);
                ])
          in
          let b = var "b" 0 10 in
          equal (option uop) None
            (rewrite m
               (Ops.sink [ Ops.v ~src:[ add a b ] Op.Stack; Ops.O.(c1 * c1) ]));
          equal int 2 !calls);
      prop "a rule is given the namings of a node in the reference's order"
        ~count:2000 ~examples:reference_examples case_gen (fun (p, u) ->
          let expected = if tried p u then namings p u [] else [] in
          cover_case p expected;
          let seen = ref [] in
          let m =
            Pm.fold (fun () ->
                [
                  Pm.rule (built p) (fun m ->
                      seen := viewed p m :: !seen;
                      None);
                ])
          in
          equal (option unit) None (Pm.rewrite m () u);
          equal (list naming) (List.map (view p) expected) (List.rev !seen));
    ]

(* Rewriting *)

let value_of u =
  match Ops.value u with
  | `Float x -> x
  | `Int n -> Bigint.to_float n
  | _ -> fail "a number"

let fconst x = Ops.float x

(* The rules of tinygrad's graph tests: fold sums and products of constants, and
   a weak integer constant into 1.0 + 2.0. *)
let simple_pm =
  Pm.v (fun () ->
      [
        Pm.rule (P.cvar ~dtype:[ Weak_int ] "x") (fun _ ->
            Some Ops.O.(float 1. + float 2.));
        Pm.rule
          P.(P.cvar "x" + P.cvar "y")
          (fun m -> Some (fconst (value_of (m "x") +. value_of (m "y"))));
        Pm.rule
          P.(P.cvar "x" * P.cvar "y" * P.cvar "z")
          (fun m ->
            Some
              (fconst
                 (value_of (m "x") *. value_of (m "y") *. value_of (m "z"))));
        Pm.rule
          P.(P.var "x" + P.cvar "c1" + P.cvar "c2")
          (fun m ->
            Some Ops.O.(m "x" + float (value_of (m "c1") +. value_of (m "c2"))));
      ])

let table pairs =
  let t = Ops.Tbl.create 4 in
  List.iter (fun (k, v) -> Ops.Tbl.replace t k v) pairs;
  t

let after m = Ops.After_sources m
let before m = Ops.Before_sources m

(* [substituted rules pass pairs u] is [u] rewritten by [pm_substitute] with the
   substitution [pairs], at the place [rules] gives it, outside call bodies. *)
let substituted ?(calls = Ops.Skip) rules pass pairs u =
  Ops.graph_rewrite ~calls ~pass ~ctx:(table pairs) u (rules Ops.pm_substitute)

(* The four ways a rewrite meets a node: each pass, after or before the
   sources. *)
let modes =
  [
    ("Fixed_point, after the sources", Ops.Fixed_point, after);
    ("Fixed_point, before the sources", Ops.Fixed_point, before);
    ("Once, after the sources", Ops.Once, after);
    ("Once, before the sources", Ops.Once, before);
  ]

let directions =
  [ ("after the sources", after); ("before the sources", before) ]

let sin u = Ops.alu u Op.Sin []

(* Every rewrite makes a new node. *)
let one_more =
  Pm.v (fun () ->
      [
        Pm.rule (P.op ~name:"n" Op.Const) (fun m ->
            match Ops.arg (m "n") with
            | Const (`Int n) -> Some (Ops.const (`Int (Bigint.succ n)))
            | _ -> None);
      ])

let three_to_four =
  Pm.v (fun () ->
      [
        Pm.rule (P.op ~arg:(Const (i 3)) Op.Const) (fun _ -> Some (Ops.int 4));
        Pm.rule (P.op ~arg:(Const (i 4)) Op.Const) (fun _ -> Some (Ops.int 3));
      ])

(* A rule that records the node it sees, and declines. *)
let label u =
  match Ops.op u with
  | Op.Const -> str Dtype.pp_const (Ops.value u)
  | o -> str Op.pp o

let recorder tag =
  Pm.v (fun () ->
      [
        Pm.rule_ctx (P.v ~op:Op.Set.all ~name:"x" ()) (fun log m ->
            log := (label (m "x") ^ tag) :: !log;
            None);
      ])

(* [visits pass rules u] is the labels of the nodes the rules [rules] see, in
   the order they see them, rewriting [u]. *)
let visits pass rules u =
  let log = ref [] in
  ignore (Ops.graph_rewrite ~calls:Skip ~pass ~ctx:log u rules);
  List.rev !log

let gate = Pm.rule (P.op Op.Add) (fun _ -> raise Ops.Bottom_up_gate)

let unreachable o =
  Pm.rule (P.op o) (fun _ -> fail "a gated node's sources were visited")

let gates =
  let a = var "a" 0 10 and b = var "b" 0 10 and c = var "c" 0 10 in
  group "Bottom_up_gate"
    [
      test
        "before the sources under Fixed_point, keeps the node and leaves its \
         sources unvisited" (fun () ->
          let m = Pm.v (fun () -> [ gate; unreachable Op.Mul ]) in
          let u = Ops.O.((a * a) + (b * c)) in
          equal uop u
            (Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
               (Before_sources m));
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule
                    P.(P.var "a" + P.var "a")
                    (fun m -> Some Ops.O.(int 2 * m "a"));
                  Pm.rule (P.op Op.Mul) (fun _ -> raise Ops.Bottom_up_gate);
                  unreachable Op.Const;
                ])
          in
          equal uop
            Ops.O.(int 2 * a)
            (Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
               Ops.O.(a + a)
               (Before_sources m)));
      cases "escapes a rewrite under Once, or from a rule after the sources"
        ~id:(fun (what, _, _) -> what)
        (List.filter
           (fun (what, _, _) -> what <> "Fixed_point, before the sources")
           modes)
        (fun (_, pass, rules) ->
          let m = Pm.v (fun () -> [ gate ]) in
          raises Ops.Bottom_up_gate (fun () ->
              Ops.graph_rewrite ~calls:Skip ~pass ~ctx:()
                Ops.O.(a + b)
                (rules m)));
    ]

let rewrite_to value u =
  let out =
    Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
      (After_sources simple_pm)
  in
  equal (pair op float_exact) (Op.Const, value) (Ops.op out, value_of out)

(* Fixed points, over expressions of weak integers *)

let fold =
  Pm.v (fun () ->
      [
        Pm.rule
          P.(P.cvar "x" + P.cvar "y")
          (fun m ->
            Some
              (Ops.const
                 (Ops.exec_alu Op.Add Weak_int
                    [ Ops.value (m "x"); Ops.value (m "y") ])));
        Pm.rule
          P.(P.cvar "x" * P.cvar "y")
          (fun m ->
            Some
              (Ops.const
                 (Ops.exec_alu Op.Mul Weak_int
                    [ Ops.value (m "x"); Ops.value (m "y") ])));
        Pm.rule P.(P.var "x" + int 0) (fun m -> Some (m "x"));
      ])

type expr = X | K of int | Plus of expr * expr | Times of expr * expr

let rec pp_expr ppf = function
  | X -> Format.pp_print_string ppf "x"
  | K n -> Format.pp_print_int ppf n
  | Plus (a, b) -> Format.fprintf ppf "(%a + %a)" pp_expr a pp_expr b
  | Times (a, b) -> Format.fprintf ppf "(%a * %a)" pp_expr a pp_expr b

let gen_expr =
  let open Gen in
  let rec go depth =
    if depth = 0 then
      frequency
        [
          (1, constant ~pp:pp_expr X); (2, map (fun n -> K n) (int_range (-3) 3));
        ]
    else
      frequency
        [
          (1, go 0);
          ( 2,
            map
              (fun (a, b) -> Plus (a, b))
              (pair (go (depth - 1)) (go (depth - 1))) );
          ( 2,
            map
              (fun (a, b) -> Times (a, b))
              (pair (go (depth - 1)) (go (depth - 1))) );
        ]
  in
  with_pp pp_expr (bind (int_range 0 5) go)

let rec expr x = function
  | X -> x
  | K n -> Ops.int n
  | Plus (a, b) -> Ops.v ~src:[ expr x a; expr x b ] Op.Add
  | Times (a, b) -> Ops.v ~src:[ expr x a; expr x b ] Op.Mul

let fixed_point =
  let x = weak_var "x" (-5) 5 in
  let a = var "a" 0 10 and b = var "b" 0 10 and c = var "c" 0 10 in
  let d = var "d" 0 10 in
  let folded u =
    Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
      (After_sources fold)
  in
  group "Fixed_point"
    [
      test "folds to a fixed point" (fun () ->
          rewrite_to 3. Ops.O.(c1 + c2);
          rewrite_to 12. Ops.O.(c1 * c2 * (c3 + c3));
          rewrite_to 6. Ops.O.(c1 + c2 + c3);
          rewrite_to 10. Ops.O.(c1 + c2 + c3 + float 4.);
          rewrite_to 7. Ops.O.(c1 + c2 + (c1 + c3));
          rewrite_to 3. (Ops.int 4));
      test "rewrites a node's result in turn" (fun () ->
          let v = fvar "v" in
          let out =
            Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
              Ops.O.(v + c1 + c2)
              (After_sources simple_pm)
          in
          equal uop Ops.O.(v + float 3.) out);
      cases "rewrites a replacement before the sources in turn" ~id:fst
        [
          ( "graph_rewrite",
            fun u pairs -> substituted before Fixed_point pairs u );
          ( "substitute",
            fun u pairs -> Ops.substitute ~calls:Skip ~pass:Fixed_point u pairs
          );
        ]
        (fun (_, rewrite) ->
          equal uop
            Ops.O.(d + c + int 4)
            (rewrite Ops.O.(a + int 4) [ (a, Ops.O.(b + c)); (b, d) ]));
      prop "rewriting a rewritten graph changes nothing" gen_expr (fun e ->
          let u = expr x e in
          cover "folds" (folded u != u);
          equal uop (folded u) (folded (folded u)));
      prop "a rewrite by rules that keep values keeps the value"
        (Gen.pair gen_expr (Gen.int_range (-5) 5))
        (fun (e, at) ->
          let u = expr x e in
          let env = [ ("x", i at) ] in
          equal value (Values.eval env u) (Values.eval env (folded u)));
      prop "before and after the sources reach one fixed point on these rules"
        gen_expr (fun e ->
          let u = expr x e in
          equal uop (folded u)
            (Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
               (Before_sources fold)));
    ]

let once =
  let a = var "a" 0 10
  and b = var "b" 0 10
  and c = var "c" 0 10
  and d = var "d" 0 10 in
  let x = fvar "x" in
  group "Once"
    [
      cases "applies a rule to a node at most once, whatever the direction"
        ~id:fst directions (fun (_, rules) ->
          equal uop (Ops.int 4)
            (Ops.graph_rewrite ~calls:Skip ~pass:Once ~ctx:() (Ops.int 3)
               (rules three_to_four)));
      cases "never rewrites a replacement again, whatever the direction" ~id:fst
        [
          ("after the sources", fun u pairs -> substituted after Once pairs u);
          ("before the sources", fun u pairs -> substituted before Once pairs u);
          ( "substitute",
            fun u pairs -> Ops.substitute ~calls:Skip ~pass:Once u pairs );
        ]
        (fun (_, rewrite) ->
          equal uop
            Ops.O.(b + c + int 4)
            (rewrite Ops.O.(a + int 4) [ (a, Ops.O.(b + c)); (b, d) ]));
      test "leaves the sources of a node a rule before the sources replaced"
        (fun () ->
          let n1 = sin x in
          equal uop
            (Ops.sqrt (sin x))
            (substituted before Once
               [ (sin x, Ops.sqrt x); (sin n1, Ops.sqrt n1) ]
               (sin n1)));
      test "accepts a replacement that holds the replaced node" (fun () ->
          equal uop
            Ops.O.(Ops.sqrt (sin x) + int 4)
            (substituted after Once
               [ (sin x, Ops.sqrt (sin x)) ]
               Ops.O.(sin x + int 4)));
    ]

let after_sources =
  let x = fvar "x" in
  group "After_sources"
    [
      test "rewrites the sources before the node rebuilt on them" (fun () ->
          let n1 = sin x in
          equal uop
            (sin (Ops.sqrt x))
            (substituted after Once
               [ (sin x, Ops.sqrt x); (sin n1, Ops.sqrt n1) ]
               (sin n1)));
      test "visits a node after its sources" (fun () ->
          equal (list string) [ "1"; "2"; "Ops.ADD" ]
            (visits Once (After_sources (recorder "")) Ops.O.(int 1 + int 2)));
    ]

let before_sources =
  group "Before_sources"
    [
      test "visits a node before its sources" (fun () ->
          equal (list string) [ "Ops.ADD"; "1"; "2" ]
            (visits Once (Before_sources (recorder "")) Ops.O.(int 1 + int 2)));
    ]

let around_sources =
  group "Around_sources"
    [
      cases
        "rewrites with before before the sources and with after once they are \
         rewritten"
        ~id:(fun (what, _) -> what)
        [ ("Fixed_point", Ops.Fixed_point); ("Once", Ops.Once) ]
        (fun (_, pass) ->
          equal (list string)
            [ "Ops.ADD bpm"; "1 bpm"; "1 pm"; "2 bpm"; "2 pm"; "Ops.ADD pm" ]
            (visits pass
               (Around_sources
                  { before = recorder " bpm"; after = recorder " pm" })
               Ops.O.(int 1 + int 2)));
      test "a match before the sources skips the node's sources and its after"
        (fun () ->
          let one = Ops.int 1 and two = Ops.int 2 in
          let bpm =
            Pm.v (fun () ->
                [
                  Pm.rule_ctx (P.v ~op:Op.Set.all ~name:"x" ()) (fun log m ->
                      let x = m "x" in
                      log := (label x ^ " bpm") :: !log;
                      if x == one then Some (Ops.int 10) else None);
                ])
          in
          equal (list string)
            [ "Ops.ADD bpm"; "1 bpm"; "2 bpm"; "2 pm"; "Ops.ADD pm" ]
            (visits Once
               (Around_sources { before = bpm; after = recorder " pm" })
               Ops.O.(one + two)));
    ]

let rewriting =
  let a = var "a" 0 10 in
  let three = Ops.int 3 and four = Ops.int 4 in
  group "graph_rewrite"
    [
      test "keeps shared nodes shared" (fun () ->
          let v1 = fvar "v" and v2 = fvar "v" in
          let out =
            Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
              Ops.O.(v1 + v2)
              (After_sources (Pm.v (fun () -> [])))
          in
          equal uop (Ops.nth out 0) (Ops.nth out 1));
      cases "a rule that returns its node declines, whatever the direction"
        ~id:fst directions (fun (_, rules) ->
          let m =
            Pm.v (fun () ->
                [ Pm.rule (P.op ~name:"x" Op.Param) (fun m -> Some (m "x")) ])
          in
          equal uop a
            (Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() a (rules m)));
      cases "a node can become a call that holds it"
        ~id:(fun (what, _, _) -> what)
        modes
        (fun (_, pass, rules) ->
          let staged = Ops.stage (fvar "a") [] in
          let call =
            Ops.call (Ops.native ~returns:(Ops.Like staged) (Ops.Symbol "f")) []
          in
          equal uop (Ops.sink [ call ])
            (substituted rules pass [ (staged, call) ] (Ops.sink [ staged ])));
      cases "a body is rewritten only under Enter, its arguments always"
        ~id:(fun (what, _, _, _, _) -> what)
        (List.concat_map
           (fun (mode, pass, rules) ->
             [
               (mode ^ ", Skip", pass, rules, Ops.Skip, three);
               (mode ^ ", Enter", pass, rules, Ops.Enter, four);
             ])
           modes)
        (fun (_, pass, rules, calls, body) ->
          let call =
            Ops.call
              (Ops.native ~returns:(Ops.Like three) (Ops.Symbol "f"))
              [ three ]
          in
          equal uop
            (Ops.call
               (Ops.native ~returns:(Ops.Like body) (Ops.Symbol "f"))
               [ four ])
            (substituted ~calls rules pass [ (three, four) ] call));
      cases "a body shared with a sibling is left alone, the sibling rewritten"
        ~id:(fun (what, _, _) -> what)
        modes
        (fun (_, pass, rules) ->
          let call =
            Ops.call (Ops.native ~returns:(Ops.Like three) (Ops.Symbol "f")) []
          in
          equal (pair uop uop)
            (Ops.sink [ call; four ], Ops.sink [ four; call ])
            ( substituted rules pass [ (three, four) ] (Ops.sink [ call; three ]),
              substituted rules pass
                [ (three, four) ]
                (Ops.sink [ three; call ]) ));
      cases "a where rebuilt on an Invalid branch keeps its committed type"
        ~id:(fun (what, _, _) -> what)
        modes
        (fun (_, pass, rules) ->
          (* The weak zero takes its width from [x], and Invalid states none:
             the rebuilt where commits the zero at the where's type. *)
          let x = fvar ~dtype:Float64 "x" and c = flag "c" in
          let invalid = Ops.const `Invalid in
          let where y z = Ops.v Op.Where ~src:[ c; y; z ] in
          equal uop
            (where invalid (Ops.float ~dtype:Float64 0.))
            (substituted rules pass [ (x, invalid) ] (where x (Ops.float 0.))));
      cases "rejects rules that never settle, whatever the direction" ~id:fst
        directions (fun (_, rules) ->
          rejects (fun () ->
              Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() three
                (rules three_to_four)));
      cases "rejects a rule that makes new nodes without end" ~id:fst directions
        (fun (_, rules) ->
          Setting.context
            [ B (Setting.rewrite_stack_limit, 8) ]
            (fun () ->
              rejects (fun () ->
                  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() three
                    (rules one_more))));
      cases "rejects a replacement that depends on the node it replaces"
        ~id:(fun (what, _, _) -> what)
        (let s = sin (fvar "a") and x = fvar "a" and y = fvar "b" in
         [
           ( "after the sources",
             after,
             fun () -> ([ (s, Ops.sqrt s) ], Ops.sink [ s ]) );
           ( "before the sources",
             before,
             fun () -> ([ (s, Ops.sqrt s) ], Ops.sink [ s ]) );
           ( "before the sources, through another replacement",
             before,
             fun () -> ([ (x, Ops.sqrt y); (y, sin x) ], Ops.sink [ x ]) );
         ])
        (fun (_, rules, input) ->
          let pairs, u = input () in
          rejects (fun () -> substituted rules Fixed_point pairs u));
      test "rejects a call whose argument depends on the call" (fun () ->
          let staged = Ops.stage (fvar "a") [] in
          let m =
            Pm.v (fun () ->
                [
                  Pm.rule (P.op ~name:"x" Op.Stage) (fun m ->
                      Some
                        (Ops.call
                           (Ops.native
                              ~returns:(Ops.Like (Shape.param_like (m "x") 0))
                              (Ops.Symbol "f"))
                           [ m "x" ]));
                ])
          in
          rejects (fun () ->
              Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
                (Ops.sink [ staged ]) (Before_sources m)));
      test "rewrites a graph of more nodes than rewrite_stack_limit" (fun () ->
          let wide = Ops.sink (List.init 64 (fun n -> Ops.int n)) in
          Setting.context
            [ B (Setting.rewrite_stack_limit, 8) ]
            (fun () ->
              equal uop wide
                (Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() wide
                   (After_sources (Pm.v (fun () -> []))))));
      test "a rewrite after one an exception ended rewrites as a fresh domain"
        (fun () ->
          let raising =
            Pm.v (fun () ->
                [
                  Pm.rule
                    (P.op ~arg:(Const (`Float 3.)) Op.Const)
                    (fun _ -> raise Exit);
                  Pm.rule
                    (P.op ~arg:(Const (`Float 1.)) Op.Const)
                    (fun _ -> Some (fvar "one"));
                ])
          in
          let wide =
            Ops.sink (List.init 64 (fun k -> fconst (Float.of_int k)))
          in
          let u =
            Ops.sink
              (Ops.int 0
               :: List.init 64 (fun k -> fconst (Float.of_int k +. 0.5))
              @ [ Ops.O.(c1 + c2) ])
          in
          let rewrite () =
            Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
              (Around_sources { before = simple_pm; after = simple_pm })
          in
          let expected = Domain.join (Domain.spawn rewrite) in
          raises Exit (fun () ->
              Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() wide
                (After_sources raising));
          raises Exit (fun () ->
              Ops.graph_rewrite ~calls:Skip ~pass:Once ~ctx:() wide
                (After_sources raising));
          equal uop expected (rewrite ()));
    ]

let substituting =
  let a = var "a" 0 10 and b = var "b" 0 10 and c = var "c" 0 10 in
  let x = fvar "x" in
  group "substitute"
    [
      group "replaces each node as substitution.golden states"
        [ Golden.graph "substitution.golden" Goldens.substitution ];
      cases "replaces a node wherever it is" ~id:fst
        [ ("Fixed_point", Ops.Fixed_point); ("Once", Ops.Once) ]
        (fun (_, pass) ->
          equal uops
            Ops.O.[ b + int 4; c + int 4 + c; b + int 4 + (b + int 5) ]
            [
              Ops.substitute ~calls:Skip ~pass Ops.O.(a + int 4) [ (a, b) ];
              Ops.substitute ~calls:Skip ~pass
                Ops.O.(a + int 4 + b)
                [ (a, c); (b, c) ];
              Ops.substitute ~calls:Skip ~pass
                Ops.O.(a + int 4 + (a + int 5))
                [ (a, b) ];
            ]);
      test "replaces the node nearest the root first" (fun () ->
          let y = fvar "y" in
          equal uop (sin y)
            (Ops.substitute ~calls:Skip ~pass:Fixed_point
               (sin (sin x))
               [ (sin x, y) ]);
          equal uop
            (sin (Ops.sqrt x))
            (Ops.substitute ~calls:Skip ~pass:Fixed_point
               (sin (sin x))
               [ (sin x, Ops.sqrt x) ]);
          equal uop
            (Ops.sqrt (Ops.sqrt x))
            (Ops.substitute ~calls:Skip ~pass:Fixed_point
               (sin (sin x))
               [ (sin x, Ops.sqrt x); (sin (sin x), Ops.sqrt (sin x)) ]));
      test "ignores nodes paired with themselves" (fun () ->
          let e = Ops.O.(a + int 4) in
          equal uops [ e; e ]
            [
              Ops.substitute ~calls:Skip ~pass:Fixed_point e [ (a, a) ];
              Ops.substitute ~calls:Skip ~pass:Fixed_point e [];
            ]);
      test "rewrites with extra_pm too, never inside a replacement" (fun () ->
          let three = Ops.int 3 and four = Ops.int 4 in
          let s = Ops.O.(three + four) in
          let visit =
            Pm.v (fun () ->
                [
                  Pm.rule (P.op ~name:"c" Op.Const) (fun m ->
                      let c = m "c" in
                      if c == three || c == four then
                        fail "entered the replaced node"
                      else None);
                ])
          in
          equal uop
            Ops.O.(int 7 + int 2)
            (Ops.substitute ~calls:Skip ~pass:Fixed_point
               ~extra_pm:(Pm.with_ctx visit)
               Ops.O.(s + int 2)
               [ (s, Ops.int 7) ]));
      cases "rewrites a call's body under Enter alone" ~id:fst
        (let three = Ops.int 3 and four = Ops.int 4 in
         [
           ("Skip", (Ops.Skip, three, four)); ("Enter", (Ops.Enter, four, four));
         ])
        (fun (_, (calls, body, arg)) ->
          let three = Ops.int 3 and four = Ops.int 4 in
          let call =
            Ops.call
              (Ops.native ~returns:(Ops.Like three) (Ops.Symbol "f"))
              [ three ]
          in
          equal uop
            (Ops.call
               (Ops.native ~returns:(Ops.Like body) (Ops.Symbol "f"))
               [ arg ])
            (Ops.substitute ~calls ~pass:Fixed_point call [ (three, four) ]));
      prop "is idempotent when no replacement holds a replaced node"
        Nodes.gen_recipe (fun r ->
          let vars = Nodes.leaves () in
          let u = Nodes.build vars r in
          cover "replaces" (List.memq vars.(0) (Ops.toposort ~calls:Enter u));
          let f u =
            Ops.substitute ~calls:Skip ~pass:Fixed_point u
              [ (vars.(0), Ops.O.(vars.(1) + int 1)) ]
          in
          equal uop (f u) (f (f u)));
    ]

let trips =
  let r = Ops.range ~axis_type:Loop (Int 8) [ 0 ] in
  let q = Ops.range ~axis_type:Loop (Int 8) [ 1 ] in
  let three = Ops.int 3 and four = Ops.int 4 in
  group "at_trip"
    [
      test "reads the trip where the node reads the range" (fun () ->
          equal uop
            Ops.O.(three * four)
            (Ops.at_trip Ops.O.(r * four) [ (r, three) ]));
      test "reads a trip that reads the range itself" (fun () ->
          equal uop
            Ops.O.((r + three) * four)
            (Ops.at_trip Ops.O.(r * four) [ (r, Ops.O.(r + three)) ]));
      test "leaves its range to a reduce" (fun () ->
          let sum = Ops.reduce r Op.Add [ r ] in
          equal uop
            Ops.O.(three + sum)
            (Ops.at_trip Ops.O.(r + sum) [ (r, three) ]));
      test "leaves its range to a loop that storage waits for" (fun () ->
          let cells = Shape.param ~shape:[ Int 8 ] 0 Dtype.Int32 in
          let store = Ops.store (Ops.index cells [ r ]) (Ops.cast r Int32) in
          let stored = Ops.after cells [ Ops.end_ store [ r ] ] in
          equal uop
            (Ops.index stored [ three ])
            (Ops.at_trip (Ops.index stored [ r ]) [ (r, three) ]));
      test "puts the trips of other ranges under a node that closes one"
        (fun () ->
          let sum u = Ops.reduce u Op.Add [ r ] in
          equal uop
            (sum Ops.O.(r + four))
            (Ops.at_trip (sum Ops.O.(r + q)) [ (r, three); (q, four) ]));
      test "refuses a trip that a node under it would take for its own"
        (fun () ->
          let sum u = Ops.reduce u Op.Add [ r ] in
          rejects (fun () -> Ops.at_trip (sum Ops.O.(r + q)) [ (q, r) ]);
          equal uop (sum r) (Ops.at_trip (sum r) [ (q, r) ]));
    ]

let assumings =
  let n = weak_var "n" 1 8 in
  let r = Ops.range ~axis_type:Loop (Sym n) [ 0 ] in
  group "assuming"
    [
      test "replaces each node of the pairs, as substitute does" (fun () ->
          let a = var "a" 0 10 and b = var "b" 0 10 in
          let u = Ops.O.(a + int 4 + (a * b)) in
          equal uop
            (Ops.substitute ~calls:Skip ~pass:Fixed_point u [ (a, b) ])
            (Ops.assuming u [ (a, b) ]));
      test "leaves a range it does not replace whole, its bound included"
        (fun () ->
          equal uop
            Ops.O.(r + int 4)
            (Ops.assuming Ops.O.(r + n) [ (n, Ops.int 4) ]));
      test "assumes nothing of the range of a node inside that closes it"
        (fun () ->
          let r = Ops.range ~axis_type:Loop (Int 8) [ 1 ] in
          let early = Ops.O.(r < int 3) in
          let value = Ops.where early r (Ops.int 0) in
          let sum = Ops.reduce value Op.Add [ r ] in
          equal uop
            Ops.O.(Ops.where (Ops.bool true) r (int 0) + sum)
            (Ops.assuming Ops.O.(value + sum) [ (early, Ops.bool true) ]));
      test "leaves a call's body alone" (fun () ->
          let call =
            Ops.call (Ops.native ~returns:(Ops.Like n) (Ops.Symbol "f")) [ n ]
          in
          equal uop
            (Ops.call
               (Ops.native ~returns:(Ops.Like n) (Ops.Symbol "f"))
               [ Ops.int 4 ])
            (Ops.assuming call [ (n, Ops.int 4) ]));
    ]

let holding =
  let bounds x = (Ops.vmin x, Ops.vmax x) in
  let hold_all u xs = Ops.hold u (List.map (fun x -> (x, bounds x)) xs) in
  group "hold"
    [
      test "gives each value a parameter of its type and the bounds given"
        (fun () ->
          let a = var "a" 0 10 and x = var ~dtype:Int32 "x" 0 10 in
          let zero = `Int Bigint.zero and four = `Int (Bigint.of_int 4) in
          let u = Ops.sink [ a; x ] in
          List.iter2
            (fun value (held, p) ->
              equal uop value held;
              equal Dtypes.dtype (Ops.dtype value) (Ops.dtype p);
              equal (pair Dtypes.value Dtypes.value) (zero, four) (bounds p))
            [ a; x ]
            (Ops.hold u [ (a, (zero, four)); (x, (zero, four)) ]));
      test
        "gives no parameter that what it is held in reads, a held one included"
        (fun () ->
          (* [a] and [b] are of one type and the same bounds. *)
          let a = var "a" 0 10 and b = var "b" 0 10 in
          let u = Ops.O.((a * int 3) + (b * int 5)) in
          let outer = hold_all u [ a ] in
          let v = Ops.assuming u outer in
          let inner = hold_all v [ b ] in
          let w = Ops.assuming v inner in
          equal int 2
            (List.length
               (List.filter
                  (fun x -> Ops.op x = Op.Param)
                  (Ops.toposort ~calls:Enter w)));
          equal uop u (Ops.release (Ops.release w inner) outer));
      test "gives no parameter that a value reads, in what it is held in or not"
        (fun () ->
          let a = var "a" 0 10 and b = var "b" 0 10 in
          let p = snd (List.hd (hold_all a [ a ])) in
          let value = Ops.O.(int 10 - p) in
          List.iter
            (fun u ->
              let _, q = List.hd (hold_all u [ value ]) in
              not_equal uop p q)
            [ value; b ]);
      test "releases a value as it was, a parameter it reads included"
        (fun () ->
          let a = var "a" 0 10 in
          let u = Ops.O.(a * int 3) in
          let outer = hold_all u [ a ] in
          let v = Ops.assuming u outer in
          let less = Ops.O.(int 10 - snd (List.hd outer)) in
          let inner = [ (less, snd (List.hd outer)) ] in
          equal uop Ops.O.(less * int 3) (Ops.release v inner));
    ]

let pm_substitutes =
  let a = var "a" 0 10 and b = var "b" 0 10 and c = var "c" 0 10 in
  group "pm_substitute"
    [
      cases
        "replaces each node its context maps by its image, whatever the pass \
         and direction"
        ~id:(fun (what, _, _) -> what)
        modes
        (fun (_, pass, rules) ->
          equal uops
            Ops.O.
              [ b + int 4; c + int 4 + (c + int 5); b + int 4 + (b + int 5) ]
            [
              substituted rules pass [ (a, b) ] Ops.O.(a + int 4);
              substituted rules pass
                [ (a, c); (b, c) ]
                Ops.O.(a + int 4 + (b + int 5));
              substituted rules pass [ (a, b) ] Ops.O.(a + int 4 + (a + int 5));
            ]);
    ]

let flattening =
  let linear src = Ops.v Op.Linear ~src in
  let flat u =
    Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
      (After_sources Ops.pm_flatten_linear)
  in
  group "pm_flatten_linear"
    [
      test "Linears nested in Linears are inlined in order" (fun () ->
          let nested =
            linear [ linear [ c1; linear [ c2 ] ]; c3 ]
          in
          equal uop (linear [ c1; c2; c3 ]) (flat nested));
      test "a flat Linear stays" (fun () ->
          let u = linear [ c1; c2 ] in
          equal uop u (flat u));
    ]

let groups =
  [
    upat;
    matchers;
    gates;
    fixed_point;
    once;
    after_sources;
    before_sources;
    around_sources;
    rewriting;
    substituting;
    trips;
    assumings;
    holding;
    pm_substitutes;
    flattening;
  ]
