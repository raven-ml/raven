(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Composites: an operation that computes by others refuses naming the
   caller's argument, where it lies, and the place that resolves it, never
   a value it made. Following each refusal's remedy, a composite over
   arguments placed anywhere computes the host's bits. *)

open Windtrap
open Nx_support

let m = Nx_support.memory

module S = (val Nx_support.devices [ m 0; m 1; m 2; m 3 ])

let mesh = Nx.Mesh.v S.v [ ("a", 2); ("b", 2) ]

(* The placements of a value of rank [r] over four devices: whole, split
   along an axis, cut along an axis over either axis of a 2x2 mesh, and
   along two axes over both. *)
let candidates r =
  let axes = List.init r Fun.id in
  let mesh_cut l = Nx.Placement.mesh mesh l in
  (S.on :: List.map (fun axis -> S.split ~axis) axes)
  @ List.concat_map
      (fun a -> [ mesh_cut [ (a, [ "a" ]) ]; mesh_cut [ (a, [ "b" ]) ] ])
      axes
  @ List.concat_map
      (fun a ->
        List.filter_map
          (fun b ->
            if a = b then None
            else Some (mesh_cut [ (a, [ "a" ]); (b, [ "b" ]) ]))
          axes)
      axes

let pp_combine ppf c =
  Format.pp_print_string ppf
    (match c with Nx.Set -> "Set" | Add -> "Add" | Max -> "Max" | Min -> "Min")

(* A composite over drawn arguments: its name, each argument's name and
   value, and its result over the arguments placed by name. *)
type case = {
  by : string;
  label : string;
  args : (string * Nx.host Nx.float64_t) list;
  run : 'd. (string -> 'd Nx.Placement.t) -> float array;
}

let ints s lo hi =
  let open Gen in
  map
    (fun vs -> Nx.create Nx.float64 s (Array.map Float.of_int vs))
    (array ~size:(constant (Array.fold_left ( * ) 1 s)) (int_range lo hi))

let placed name args at =
  let x = List.assoc name args in
  Nx.place (at name) x

let to_int64 x = Nx.cast Nx.int64 x

let segments =
  let open Gen in
  let* c = of_list [ Nx.Add; Max; Min; Set ] in
  let* n = of_list [ 0; 1; 3; 4; 5 ] in
  let* cols = int_range 1 3 in
  let* k = int_range 0 3 in
  let+ ids = ints [| n |] (-1) k and+ x = ints [| n; cols |] (-4) 4 in
  let args = [ ("ids", ids); ("x", x) ] in
  let run at =
    Nx.to_array
      (Nx.reduce_segments c ~segments:k
         (to_int64 (placed "ids" args at))
         (placed "x" args at))
  in
  {
    by = "Nx.reduce_segments";
    label =
      Format.asprintf "reduce_segments %a, %d rows of %d" pp_combine c n cols;
    args;
    run;
  }

let ranges =
  let open Gen in
  let* c = of_list [ Nx.Add; Max; Min; Set ] in
  let* n = of_list [ 1; 3; 4; 5 ] in
  let* cols = int_range 1 3 in
  let* r = of_list [ 1; 2; 4 ] in
  let+ lo = ints [| r |] (-1) (n + 1)
  and+ hi = ints [| r |] (-1) (n + 1)
  and+ x = ints [| n; cols |] (-4) 4 in
  let args = [ ("lo", lo); ("hi", hi); ("x", x) ] in
  let run at =
    Nx.to_array
      (Nx.reduce_ranges c
         ~lo:(to_int64 (placed "lo" args at))
         ~hi:(to_int64 (placed "hi" args at))
         (placed "x" args at))
  in
  {
    by = "Nx.reduce_ranges";
    label =
      Format.asprintf "reduce_ranges %a, %d rows of %d" pp_combine c n cols;
    args;
    run;
  }

let moments =
  let open Gen in
  let* n = of_list [ 1; 3; 4; 5 ] in
  let* cols = int_range 1 3 in
  let* r = of_list [ 1; 2; 4 ] in
  let+ lo = ints [| r |] (-1) (n + 1)
  and+ hi = ints [| r |] (-1) (n + 1)
  and+ x = ints [| n; cols |] (-4) 4 in
  let args = [ ("lo", lo); ("hi", hi); ("x", x) ] in
  let run at =
    let mean, var =
      Nx.moments_ranges
        ~lo:(to_int64 (placed "lo" args at))
        ~hi:(to_int64 (placed "hi" args at))
        (placed "x" args at)
    in
    Array.append (Nx.to_array mean) (Nx.to_array var)
  in
  {
    by = "Nx.moments_ranges";
    label = Format.asprintf "moments_ranges, %d rows of %d" n cols;
    args;
    run;
  }

(* An update at two axes, the first selected by positions, the last by
   positions, a window or a mask. *)
let updates =
  let open Gen in
  let* rows = int_range 1 4 in
  let* cols = int_range 1 3 in
  let* k = int_range 1 3 in
  let* last = of_list [ `Positions; `Window; `Mask ] in
  let+ x = ints [| 4; cols; 3 |] (-4) 4
  and+ v = ints [| rows; cols; 1 |] (-4) 4
  and+ i = ints [| rows |] (-1) 4
  and+ j =
    match last with
    | `Positions -> ints [| k |] (-1) 3
    | `Window -> ints [||] (-1) 3
    | `Mask -> ints [| 3 |] 0 1
  in
  let args = [ ("idx.(0)", i); ("idx.(2)", j); ("v", v); ("x", x) ] in
  let run at =
    let j = placed "idx.(2)" args at in
    let last =
      match last with
      | `Positions -> Nx.T (to_int64 j)
      | `Window -> Nx.D (to_int64 j, k)
      | `Mask -> Nx.M (Nx.cast Nx.bool j)
    in
    Nx.to_array
      (Nx.set
         [ Nx.T (to_int64 (placed "idx.(0)" args at)); Nx.A; last ]
         (placed "v" args at) (placed "x" args at))
  in
  {
    by = "Nx.set";
    label = Format.asprintf "set of %d rows of %d by %d" rows cols k;
    args;
    run;
  }

let placed_case =
  let open Gen in
  with_pp
    (fun ppf (c, at) ->
      Format.fprintf ppf "%s, %a" c.label
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
           (fun ppf (name, p) ->
             Format.fprintf ppf "%s at %a" name Nx.Placement.pp p))
        at)
    (let* c = one_of [ segments; ranges; moments; updates ] in
     let place (name, x) =
       map (fun p -> (name, p)) (of_list (candidates (Nx.ndim x)))
     in
     let+ at =
       List.fold_right
         (fun arg rest ->
           let+ a = place arg and+ rest = rest in
           a :: rest)
         c.args (constant [])
     in
     (c, at))

(* The positions and bounds reach the composite as an int64 cast of the
   argument, which lies where the argument does: the cast is the caller's,
   and the composite names the value it receives. *)
let law (c, at) =
  let calls = ref 0 in
  let run at =
    incr calls;
    c.run at
  in
  let host = c.run (fun _ -> Nx.Host.on) in
  let candidates name = candidates (Nx.ndim (List.assoc name c.args)) in
  let got = remedied ~by:c.by ~candidates at run in
  cover "a refusal followed" (!calls > 1);
  cover "computed where placed" (!calls = 1);
  cover "reduce_ranges refused" (c.by = "Nx.reduce_ranges" && !calls > 1);
  cover "set refused" (c.by = "Nx.set" && !calls > 1);
  equal_elements Nx_array.Dtype.Float64 host got

(* Nx.composite's promises, over programs of calls that share the
   domain's state: each call's refusal is named as nx.mli states, whatever
   the calls before it did, a collection, an exception or a domain. *)

module S2 = (val Nx_support.devices [ m 0; m 1 ])

(* Functions that compute over values they derive from their arguments, one that
   only broadcasts them included, each with the names its refusals give its
   arguments: a function of several operations, its interface's; an operation,
   its operands' numbers. *)

type entry = {
  title : string;
  f : string;
  given : (string * Nx.host Nx.float64_t) list;
  compute : (string -> S2.d Nx.float64_t) -> float array;
}

let entry ?title f given compute =
  { title = Option.value title ~default:f; f; given; compute }

(* Distinct small integers of shape [s], so that a sum by parts is exact. *)
let whole_numbers s =
  let n = Array.fold_left ( * ) 1 s in
  Nx.reshape s (Nx.cast Nx.float64 (Nx.arange Nx.int64 1 (n + 1) 1))

let positions l = Nx.create Nx.float64 [| List.length l |] (Array.of_list l)

let table =
  let x = whole_numbers in
  let edges = positions [ 0.; 2.; 4.; 9. ]
  and mask = positions [ 0.; 1.; 1.; 0. ] in
  let out = Nx.to_array in
  let mm = Nx.Pattern.v "i j, j k, k l -> i l | j k" in
  let bool v = Nx.cast Nx.bool v and int v = Nx.cast Nx.int64 v in
  let spread = Nx.add (x [| 4; 4 |]) (Nx.mul_s (Nx.eye Nx.float64 4) 99.) in
  let key = Nx.Rng.place S2.on (Nx.Rng.key 0) in
  [
    entry "Nx.add"
      [ ("operand 0", x [| 4; 4 |]); ("operand 1", x [| 4 |]) ]
      (fun v -> out (Nx.add (v "operand 0") (v "operand 1")));
    entry "Nx.sub" ~title:"Nx.sub of a stretched axis"
      [ ("operand 0", x [| 1; 4 |]); ("operand 1", x [| 4; 1 |]) ]
      (fun v -> out (Nx.sub (v "operand 0") (v "operand 1")));
    entry "Nx.less"
      [ ("operand 0", x [| 4 |]); ("operand 1", x [| 2; 4; 4 |]) ]
      (fun v ->
        out (Nx.cast Nx.float64 (Nx.less (v "operand 0") (v "operand 1"))));
    entry "Nx.greater"
      [ ("operand 0", x [| 4; 4 |]); ("operand 1", x [| 4; 1 |]) ]
      (fun v ->
        out (Nx.cast Nx.float64 (Nx.greater (v "operand 0") (v "operand 1"))));
    entry "Nx.where"
      [
        ("operand 0", mask);
        ("operand 1", x [| 4; 1 |]);
        ("operand 2", x [| 4; 4 |]);
      ]
      (fun v ->
        out (Nx.where (bool (v "operand 0")) (v "operand 1") (v "operand 2")));
    entry "Nx.lerp"
      [
        ("operand 0", x [| 4; 4 |]);
        ("operand 1", x [| 4; 1 |]);
        ("operand 2", x [| 4 |]);
      ]
      (fun v -> out (Nx.lerp (v "operand 0") (v "operand 1") (v "operand 2")));
    entry "Nx.matmul"
      [ ("operand 0", x [| 2; 4; 4 |]); ("operand 1", x [| 4; 4 |]) ]
      (fun v -> out (Nx.matmul (v "operand 0") (v "operand 1")));
    entry "Nx.contract"
      [
        ("operand 0", x [| 2; 4 |]);
        ("operand 1", x [| 4; 2 |]);
        ("operand 2", x [| 2; 1 |]);
      ]
      (fun v ->
        out
          (Nx.contract Nx.float64 ~init:(v "operand 2")
             (Nx.Pattern.v "i j, j k -> k i | j")
             (v "operand 0") (v "operand 1")));
    entry "Nx.take_along_axis"
      [ ("operand 0", positions [ 3.; 0. ]); ("operand 1", x [| 4; 4 |]) ]
      (fun v ->
        let p = Nx.unsqueeze ~axes:[ 0 ] (v "operand 0") in
        out (Nx.take_along_axis ~axis:1 (int p) (v "operand 1")));
    entry "Nx.scatter"
      [
        ("operand 0", x [| 1; 2 |]);
        ("operand 1", x [| 1; 2 |]);
        ("operand 2", x [| 4; 4 |]);
      ]
      (fun v ->
        out
          (Nx.scatter ~axis:1
             (int (v "operand 0"))
             (v "operand 1") (v "operand 2")));
    entry "Nx.vecdot"
      [ ("a", x [| 4; 2; 4 |]); ("b", x [| 4; 4 |]) ]
      (fun v -> out (Nx.vecdot ~axis:0 (v "a") (v "b")));
    entry "Nx.outer"
      [ ("a", x [| 4 |]); ("b", x [| 4 |]) ]
      (fun v -> out (Nx.outer (v "a") (v "b")));
    entry "Nx.outer" ~title:"Nx.outer of matrices"
      [ ("a", x [| 4; 2 |]); ("b", x [| 2; 4 |]) ]
      (fun v -> out (Nx.outer (v "a") (v "b")));
    entry "Nx.cross"
      [ ("a", x [| 4; 3 |]); ("b", x [| 3 |]) ]
      (fun v -> out (Nx.cross (v "a") (v "b")));
    entry "Nx.kron"
      [ ("a", x [| 2; 4 |]); ("b", x [| 4; 2 |]) ]
      (fun v -> out (Nx.kron (v "a") (v "b")));
    entry "Nx.tile"
      [ ("x", x [| 4; 4 |]) ]
      (fun v -> out (Nx.tile [| 2; 1; 3 |] (v "x")));
    entry "Nx.repeat"
      [ ("x", x [| 4; 4 |]) ]
      (fun v -> out (Nx.repeat 2 (v "x")));
    entry "Nx.stack"
      [ ("operand 0", x [| 4; 4 |]); ("operand 1", x [| 4; 4 |]) ]
      (fun v -> out (Nx.stack ~axis:1 [ v "operand 0"; v "operand 1" ]));
    entry "Nx.combine_patches"
      [ ("p", x [| 4; 2; 4 |]) ]
      (fun v ->
        out
          (Nx.combine_patches ~stride:[| 2 |] ~output_size:[| 8 |]
             ~kernel_size:[| 2 |] (v "p")));
    entry "Nx.extract"
      [ ("c", mask); ("x", x [| 4 |]) ]
      (fun v -> out (Nx.extract ~size:3 ~fill:0. (v "c") (v "x")));
    entry "Nx.slice"
      [ ("idx.(1)", mask); ("x", x [| 4; 4 |]) ]
      (fun v -> out (Nx.slice [ Nx.A; Nx.M (bool (v "idx.(1)")) ] (v "x")));
    entry "Nx.einsum"
      [ ("x1", x [| 4; 2 |]); ("x2", x [| 2; 4 |]); ("x3", x [| 4; 4 |]) ]
      (fun v -> out (Nx.einsum mm [ v "x1"; v "x2"; v "x3" ]));
    entry "Nx.multi_dot"
      [ ("x1", x [| 4; 4 |]); ("x2", x [| 4; 4 |]); ("x3", x [| 4; 2 |]) ]
      (fun v -> out (Nx.multi_dot [ v "x1"; v "x2"; v "x3" ]));
    entry "Nx.matrix_power"
      [ ("a", x [| 4; 4 |]) ]
      (fun v -> out (Nx.matrix_power (v "a") 3));
    entry "Nx.searchsorted_along_axis"
      [ ("s", x [| 4; 4 |]); ("v", x [| 4; 2 |]) ]
      (fun v ->
        out
          (Nx.cast Nx.float64
             (Nx.searchsorted_along_axis ~axis:1 ~side:`Left (v "s") (v "v"))));
    entry "Nx.histogram"
      [ ("e1", edges); ("x1", x [| 4 |]); ("e2", edges); ("x2", x [| 4 |]) ]
      (fun v ->
        out
          (Nx.cast Nx.float64
             (Nx.histogram [ (v "e1", v "x1"); (v "e2", v "x2") ])));
    entry "Nx.weighted_histogram"
      [ ("weights", x [| 4 |]); ("e1", edges); ("x1", x [| 4 |]) ]
      (fun v ->
        out (Nx.weighted_histogram ~weights:(v "weights") [ (v "e1", v "x1") ]));
    entry "Nx.rms_norm"
      [ ("scale", x [| 4 |]); ("x", x [| 4; 4 |]) ]
      (fun v -> out (Nx.rms_norm ~scale:(v "scale") (v "x")));
    entry "Nx.rms_norm" ~title:"Nx.rms_norm of donated values"
      [ ("scale", x [| 4 |]); ("x", x [| 4; 4 |]) ]
      (fun v ->
        out (Nx.rms_norm ~scale:(Nx.donate (v "scale")) (Nx.donate (v "x"))));
    entry "Nx.standardize"
      [ ("scale", x [| 4 |]); ("shift", x [| 4; 1 |]); ("x", x [| 4; 4 |]) ]
      (fun v ->
        out (Nx.standardize ~scale:(v "scale") ~shift:(v "shift") (v "x")));
    entry "Nx.softmax"
      [ ("where", mask); ("x", x [| 4; 4 |]) ]
      (fun v -> out (Nx.softmax ~axes:[ 0 ] ~where:(bool (v "where")) (v "x")));
    entry "Nx.solve"
      [ ("a", spread); ("b", x [| 4 |]) ]
      (fun v -> out (Nx.solve (v "a") (v "b")));
    entry "Nx.stft"
      [ ("win", x [| 4 |]); ("x", x [| 2; 8 |]) ]
      (fun v ->
        out
          (Nx.real Nx.float64
             (Nx.stft Nx.complex128 ~window:4 ~win:(v "win") (v "x"))));
    entry "Nx.dct"
      [ ("x", x [| 4; 4 |]) ]
      (fun v -> out (Nx.dct ~axes:[ 0 ] (v "x")));
    entry "Nx.rearrange"
      [ ("x", x [| 4; 4 |]) ]
      (fun v -> out (Nx.rearrange (Nx.Pattern.v "a b -> (b a)") (v "x")));
    entry "Nx.correlate"
      [ ("x", x [| 4; 8 |]); ("kernel", x [| 3 |]) ]
      (fun v -> out (Nx.correlate (v "x") (v "kernel")));
    entry "Nx.conv"
      [ ("x", x [| 4; 8; 2 |]); ("w", x [| 2; 3; 2 |]); ("init", x [| 2 |]) ]
      (fun v -> out (Nx.conv ~init:(v "init") (v "x") (v "w")));
    entry "Nx.conv_transpose"
      [ ("x", x [| 4; 8; 2 |]); ("w", x [| 2; 3; 2 |]) ]
      (fun v -> out (Nx.conv_transpose (v "x") (v "w")));
    entry "Nx.inverse_cdf"
      [ ("w", x [| 4 |]); ("u", positions [ 0.; 0.25; 0.5; 1. ]) ]
      (fun v -> out (Nx.cast Nx.float64 (Nx.inverse_cdf (v "w") (v "u"))));
    entry "Nx.Rng.beta"
      [ ("a", x [| 4; 4 |]); ("b", x [| 4 |]) ]
      (fun v -> out (Nx.Rng.beta ~key (v "a") (v "b")));
    entry "Nx.Rng.beta" ~title:"Nx.Rng.beta of a stretched axis"
      [ ("a", x [| 1; 4 |]); ("b", x [| 4; 1 |]) ]
      (fun v -> out (Nx.Rng.beta ~key (v "a") (v "b")));
    entry "Nx.Rng.truncated_normal"
      [ ("lower", mask); ("upper", x [| 4; 4 |]) ]
      (fun v -> out (Nx.Rng.truncated_normal ~key (v "lower") (v "upper")));
    entry "Nx.Rng.randint"
      [ ("low", mask); ("high", Nx.add_s (x [| 4; 1 |]) 1.) ]
      (fun v ->
        let draws = Nx.Rng.randint ~key ~low:(int (v "low")) (int (v "high")) in
        out (Nx.cast Nx.float64 draws));
    entry "Nx.Rng.gamma"
      [ ("a", x [| 4; 1 |]); ("key", x [| 4; 2 |]) ]
      (fun v ->
        let key = Nx.Rng.of_tensor (Nx.cast Nx.int32 (v "key")) in
        out (Nx.Rng.gamma ~key (v "a")));
  ]

(* Every placement of the arguments, each whole or split along an axis, a key
   not along its words. *)
let named_everywhere e =
  let along name x =
    let r = if name = "key" then Nx.ndim x - 1 else Nx.ndim x in
    S2.on :: List.init r (fun axis -> S2.split ~axis)
  in
  let candidates name = along name (List.assoc name e.given) in
  let run at =
    e.compute (fun name -> Nx.place (at name) (List.assoc name e.given))
  in
  let whole = run (fun _ -> S2.on) in
  let rec each at = function
    | [] ->
        equal
          (array (float_rel ~rel:1e-12 ~abs:1e-12))
          whole
          (remedied ~by:e.f ~candidates at run)
    | (name, x) :: rest ->
        List.iter (fun p -> each ((name, p) :: at) rest) (along name x)
  in
  each [] e.given

let message f =
  match f () with
  | _ -> "no refusal"
  | exception Invalid_argument m -> m
  | exception e -> Printexc.to_string e

(* The refusal by [by] of its argument [name], read whole where it lies
   split. *)
let read_whole by name =
  Printf.sprintf
    "%s: %s lies at split ~axis:0 [m0; m1] and is read at on [m0; m1]; \
     Nx.place (Placement.on s) %s"
    by name name

(* The operation [by]'s own refusal of its first operand so. *)
let unnamed by =
  Printf.sprintf
    "%s: operand 0 lies at split ~axis:0 [m0; m1] and is read at on [m0; \
     m1]; Nx.place (Placement.on s) x"
    by

(* A sort reads its axis whole, so it refuses an operand split along it. *)
let sorted x = fst (Nx.sort x)

let value = abstract "v"

let split () = Nx.place (S2.split ~axis:0) (Nx.arange Nx.int64 0 4 1)

let open_ ~by v f = Nx.composite ~by [ Arg ("x", v) ] f

(* [depth] composites, each over a value the outer one derives, with a
   collection before the refusal: the outermost's argument is named. *)
let nested (depth, collect) v =
  let rec go d x =
    if d > depth then begin
      if collect then Gc.full_major ();
      sorted (Nx.neg x)
    end
    else open_ ~by:(Printf.sprintf "c%d" d) x (fun () -> go (d + 1) (Nx.neg x))
  in
  message (fun () -> open_ ~by:"c0" v (fun () -> go 1 (Nx.neg v)))

(* A composite that returned a value derived from its argument, an outer
   one's: refused after it ends, the outer one's argument is named. *)
let after_inner v =
  message (fun () ->
      open_ ~by:"c0" v (fun () ->
          let a = Nx.neg v in
          let inner = open_ ~by:"c1" a (fun () -> Nx.neg a) in
          sorted (Nx.neg inner)))

(* An argument whole on every device beside the split one: the remedy
   leaves it where it lies, so the split one is named. *)
let passed_over v =
  let whole = Nx.place S2.on (Nx.arange Nx.int64 0 4 1) in
  message (fun () ->
      Nx.composite ~by:"two" [ Arg ("a", whole); Arg ("b", v) ] (fun () ->
          sorted (Nx.add whole v)))

(* A value the composite makes, derived from no argument: the operation's
   own message. *)
let underived v =
  message (fun () ->
      open_ ~by:"c0" v (fun () ->
          sorted (Nx.zeros_at (S2.split ~axis:0) Nx.int64 [| 4 |])))

(* A body that raises another exception leaves nothing open behind it. *)
let raising v =
  message (fun () ->
      open_ ~by:"c0" v (fun () ->
          ignore (Nx.neg v);
          raise Exit))

(* Outside any composite, the operation's own message. *)
let plain v = message (fun () -> sorted (Nx.neg v))

(* Another domain notes nothing: its refusal is the operation's own. *)
let other_domain v =
  open_ ~by:"c0" v (fun () ->
      let derived = Nx.neg v in
      Domain.join (Domain.spawn (fun () -> message (fun () -> sorted derived))))

(* map_segments over ids whole and rows split: a refusal inside [f], of a
   value derived from its rows, names [x]. *)
let in_f v =
  let ids = Nx.place S2.on (Nx.create Nx.int64 [| 4 |] [| 0L; 1L; 0L; 1L |]) in
  let x = Nx.reshape [| 4; 1 |] (Nx.cast Nx.float32 v) in
  let entered = ref false in
  let f _ rows =
    entered := true;
    Nx.add_s (fst (Nx.sort ~axis:0 rows)) 0.
  in
  let m = message (fun () -> Nx.map_segments ~segments:2 ids f x) in
  if !entered then m else "f not entered"

let commands =
  let sort = "Nx.sort" in
  let state =
    Gen.with_pp
      (fun ppf (d, c) -> Format.fprintf ppf "%d%s" d (if c then " gc" else ""))
      Gen.(pair (int_range 1 3) bool)
  in
  [
    command "split" (Gen.unit @-> makes value) (fun () -> ()) split;
    command "nested" (state @-> value ^-> returns string)
      (fun _ () -> read_whole "c0" "x") nested;
    command "after_inner" (value ^-> returns string)
      (fun () -> read_whole "c0" "x") after_inner;
    command "passed_over" (value ^-> returns string)
      (fun () -> read_whole "two" "b") passed_over;
    command "underived" (value ^-> returns string)
      (fun () -> unnamed sort) underived;
    command "raising" (value ^-> returns string)
      (fun () -> Printexc.to_string Exit) raising;
    command "plain" (value ^-> returns string) (fun () -> unnamed sort) plain;
    command "other_domain" (value ^-> returns string)
      (fun () -> unnamed sort) other_domain;
    command "in_f" (value ^-> returns string)
      (fun () -> read_whole "Nx.map_segments" "x") in_f;
  ]

(* Over arguments whole at one placement, Nx.composite is its body: it
   allocates no word more than the body alone, so it opens no frame and
   notes nothing. The body reshapes an argument, which a frame would note.
   A computation's words depend on whether a collected buffer is back in
   rig's cache when it allocates, which the collector's and the devices'
   timing decide; a movement allocates no buffer. A collection beforehand
   runs the finalisers that earlier calls left pending. *)
let test_together () =
  let whole = Nx.place S2.on (Nx.arange Nx.int64 0 4 1) in
  let host = Nx.arange Nx.int64 0 4 1 in
  let words f =
    f ();
    Gc.full_major ();
    let before = Gc.minor_words () in
    for _ = 1 to 10 do
      f ()
    done;
    Gc.minor_words () -. before
  in
  let check msg x args =
    let body () = ignore (Sys.opaque_identity (Nx.reshape [| 2; 2 |] x)) in
    equal ~msg float_exact (words body)
      (words (fun () -> Nx.composite ~by:"t" args body))
  in
  check "one value" whole [ Nx.Arg ("a", whole) ];
  check "two at one placement" whole [ Nx.Arg ("a", whole); Arg ("b", whole) ];
  check "parts" whole [ Nx.Parts ("w", "f", [ Nx.P whole; P whole ]) ];
  check "on the host" host [ Nx.Arg ("a", host); Arg ("b", host) ]

(* A structure's part refused names the structure, where the part lies, and the
   structure's own placing function. *)
let test_parts () =
  let v = split () in
  let m =
    message (fun () ->
        Nx.composite ~by:"c0"
          [ Nx.Parts ("w", "Example.place", [ Nx.P v ]) ]
          (fun () -> sorted (Nx.neg v)))
  in
  starts_with
    ~prefix:"c0: w lies at split ~axis:0 [m0; m1] and is read at on [m0; m1]; "
    m;
  contains ~sub:"Example.place (" m;
  ends_with ~suffix:" w" m

(* A value made from an argument inside [f] and dropped, which a frame that held
   what it noted would keep. *)
let[@inline never] [@local never] derive_dropped v slot =
  Weak.set slot 0 (Some (Nx.neg v))

let test_collectable () =
  let v = split () in
  let slot = Weak.create 1 in
  Nx.composite ~by:"c0"
    [ Nx.Arg ("x", v) ]
    (fun () ->
      derive_dropped v slot;
      Gc.full_major ();
      is_none (Weak.get slot 0))

let () =
  exit
    (run "nx composites"
       [
         group "refusals"
           [
             prop
               "a composite's refusal names the caller's argument and the \
                place that resolves it"
               placed_case law;
             cases
               ~id:(fun e -> e.title)
               "a function names its argument wherever each lies" table
               named_everywhere;
             stateful ~count:50
               "Nx.composite names the outermost frame's argument, \
                passes over one the remedy leaves, and leaves no state"
               commands;
           ];
         group "noting"
           [
             test "a structure's refusal names it, its part and its place"
               test_parts;
             test "an operation inside a composite holds no value alive"
               test_collectable;
           ];
         group "together"
           [ test "a composite over values whole together is its body"
               test_together ];
       ])
