(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rune.jit over the software devices of one set: a compiled call over values
   cut across two, three or four devices, a 2 x 2 mesh, or whole on each, gives
   eager's placements, exact functions' bits and the other functions' values
   within rune.mli's classes, for even, uneven and empty windows. It compiles
   (no call is evaluated), each device runs its own kernels, and its gradient
   is eager's. A map over an axis cut one row per device compiles as
   per-device code. Written positions compile as eagerly, on the host too. *)

open Windtrap
open Rune_support
open Witness
module T = Nx.Ptree

let f32 = Nx.float32
let m = Nx_support.memory

module One = (val Nx.devices [ m 0 ])
module Two = (val Nx.devices [ m 0; m 1 ])
module Three = (val Nx.devices [ m 0; m 1; m 2 ])
module Four = (val Nx.devices [ m 0; m 1; m 2; m 3 ])

let mesh = Nx.Mesh.v Four.v [ ("x", 2); ("y", 2) ]

(* Placements

   A placement over one of the sets: cut along an axis, whole on each device,
   whole on one, or over the mesh's two axes. *)

type cut = On | Split of int | Device of int | Mesh of int * int

let pp_cut ppf = function
  | On -> Format.pp_print_string ppf "on"
  | Split a -> Format.fprintf ppf "split ~axis:%d" a
  | Device k -> Format.fprintf ppf "device %d" k
  | Mesh (a, b) -> Format.fprintf ppf "mesh axis %d over x, %d over y" a b

(* A set, the mesh over it where it has four devices, and its compiled functions
   by name: a law that draws its cases from a few forms compiles one function
   per form and set, and calls it at each case, so that a form's program traces
   and compiles once. *)
type 'd set = {
  s : 'd Nx.Devices.t;
  mesh : 'd Nx.Mesh.t option;
  calls :
    (string, 'd Nx.float32_t -> 'd Nx.float32_t -> 'd Nx.float32_t) Hashtbl.t;
  pairs :
    ( string,
      'd Nx.float32_t -> 'd Nx.float32_t -> 'd Nx.float32_t * 'd Nx.float32_t
    )
    Hashtbl.t;
  switches :
    (string, 'd Nx.int32_t -> 'd Nx.float32_t -> 'd Nx.float32_t) Hashtbl.t;
  checks :
    (string, 'd Nx.bool_t -> 'd Nx.float32_t -> 'd Nx.float32_t) Hashtbl.t;
  lists : (string, 'd Nx.float32_t list -> 'd Nx.float32_t list) Hashtbl.t;
  keys :
    ( string,
      'd Nx.Placement.t option ref * ('d Nx.Rng.key -> 'd Nx.float32_t) )
    Hashtbl.t;
  emits :
    ( string,
      'd Nx.float32_t Rune.Probe.t * ('d Nx.float32_t -> 'd Nx.float32_t) )
    Hashtbl.t;
  scan_emits :
    ( string,
      'd Nx.float32_t Rune.Probe.t
      * ('d Nx.float32_t -> 'd Nx.float32_t * 'd Nx.float32_t) )
    Hashtbl.t;
}

let set ?mesh s =
  {
    s;
    mesh;
    calls = Hashtbl.create 64;
    pairs = Hashtbl.create 16;
    switches = Hashtbl.create 8;
    checks = Hashtbl.create 16;
    lists = Hashtbl.create 64;
    keys = Hashtbl.create 4;
    emits = Hashtbl.create 16;
    scan_emits = Hashtbl.create 16;
  }

(* [table]'s function named [key], made by [make] if it has none. *)
let kept table key make =
  match Hashtbl.find_opt table key with
  | Some f -> f
  | None ->
      let f = make () in
      Hashtbl.add table key f;
      f

let at (type d) (set : d set) c : d Nx.Placement.t =
  match (c, set.mesh) with
  | On, _ -> Nx.Placement.on set.s
  | Split axis, _ -> Nx.Placement.split ~axis set.s
  | Device k, _ -> Nx.Placement.device set.s (m k)
  | Mesh (a, b), Some mesh ->
      Nx.Placement.mesh mesh [ (a, [ "x" ]); (b, [ "y" ]) ]
  | Mesh _, None -> invalid_arg "a mesh of four devices"

(* A law over the set of [n] devices. *)
type law = { law : 'd. 'd set -> unit }

(* A function over the set of [n] devices, as a law is. *)
type 'r of_set = { at_set : 'd. 'd set -> 'r }

let one = set One.v
let two = set Two.v
let three = set Three.v
let four = set ~mesh Four.v
let host = set Nx.Host.v

let over n { law } =
  match n with 1 -> law one | 2 -> law two | 3 -> law three | _ -> law four

let over_set n { at_set } =
  match n with
  | 1 -> at_set one
  | 2 -> at_set two
  | 3 -> at_set three
  | _ -> at_set four

(* A value of [shape] on the host, of elements in [-1, 1] that depend on [seed]
   and their index. *)
let value ?(seed = 0) shape =
  let n = Array.fold_left ( * ) 1 shape in
  Nx.create f32 shape
    (Array.init n (fun i -> sin (float_of_int ((seed * 7919) + i + 1))))

(* [f] compiled over [x] and [y] gives [eager], computing no call evaluated. *)
let compiled f x y =
  let before = Rune.evaluations () in
  let r =
    outcome (fun () -> Rune.jit T.(tensor @-> tensor @-> returns tensor) f x y)
  in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  r

(* [compiled] of the function [set] keeps under [key], [f] compiled at its first
   call. *)
let compiled_as set key f x y =
  let sig2 = T.(tensor @-> tensor @-> returns tensor) in
  let g = kept set.calls key (fun () -> Rune.jit sig2 f) in
  let before = Rune.evaluations () in
  let r = outcome (fun () -> g x y) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  r

(* Functions of the same arguments whose results share no intermediate value
   compile in one program, which [set] keeps under [key]: [Some rs], each
   function's result at [xs], where the program computes, and [None] where it
   raises, so that each function's outcome is then taken alone. *)
let compiled_all set key fs xs =
  let s = T.(list tensor @-> returns (list tensor)) in
  let all xs = List.map (fun f -> f xs) fs in
  let g = kept set.lists key (fun () -> Rune.jit s all) in
  let before = Rune.evaluations () in
  match g xs with
  | rs ->
      Compiled.here ();
      equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
      Some rs
  | exception Invalid_argument _ -> None

(* Each of [named]'s functions of [x], with its outcome eagerly and compiled:
   all in one program ({!compiled_all}) where it computes, else each alone. *)
let each_compiled set key named x =
  let one f = function [ x ] -> f x | _ -> invalid_arg "one argument" in
  let jits =
    match compiled_all set key (List.map (fun (_, f) -> one f) named) [ x ] with
    | Some rs -> List.map (fun r -> Value r) rs
    | None ->
        List.map
          (fun (name, f) ->
            compiled_as set (key ^ ", " ^ name) (fun x _ -> f x) x x)
          named
  in
  List.map2
    (fun (name, f) jit -> (name, outcome (fun () -> f x), jit))
    named jits

let omap f = function Value v -> Value (f v) | Raised m -> Raised m
let placement () = Testable.make ~pp:Nx.Placement.pp ~equal:Nx.Placement.equal

(* A value as a check reads it: its placement, printed, and its elements at
   float64. *)
let read x =
  ( Format.asprintf "%a" Nx.Placement.pp (Nx.placement x),
    Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) )

(* [jit] lies where [eager] does, within [bound] of it elementwise, NaN where it
   is NaN, both as {!read} reads them. *)
let within_read ~bound (ep, e) (jp, j) =
  equal ~msg:"placement" string ep jp;
  Array.iteri
    (fun i ei ->
      if Float.is_nan ei then equal ~msg:"NaN" float_exact Float.nan j.(i)
      else
        less
          ~msg:(Printf.sprintf "distance at %d" i)
          float_exact
          ~than:(bound.(i) +. Float.min_float)
          (Float.abs (j.(i) -. ei)))
    e

(* [within_read] of [eager] and [jit]. *)
let within ~bound eager jit =
  within_read ~bound:(Nx.to_array bound) (read eager) (read jit)

(* [γ(k)] at [float32]. *)
let gamma k =
  let u = ldexp 1. (-24) in
  let k = float_of_int k in
  k *. u /. (1. -. (k *. u))

(* [γ(k, 2u)] at [float32], a contraction's bound ({!Nx.contract}). *)
let product k =
  let v = ldexp 1. (-23) in
  let k = float_of_int k in
  k *. v /. (1. -. (k *. v))

(* Cases

   A form, a set of [n] devices, a shape and placements of the operands, and a
   seed of their elements. A program compiles once per form, so a law draws its
   forms from a few, each of whose cut axes holds no element, fewer than the
   devices, or an even or uneven number of them, and draws its elements from the
   seed. *)

type case = { n : int; shape : int array; x : cut; y : cut; seed : int }

let pp_case ppf c =
  Format.fprintf ppf "%d devices, shape %a, x %a, y %a, seed %d" c.n
    Operand.pp_shape c.shape pp_cut c.x pp_cut c.y c.seed

(* The name of [name]'s function at [c]'s form. *)
let form_key name c = Format.asprintf "%s, %a" name pp_case { c with seed = 0 }

(* One of [forms], with a drawn seed: [seeded] sets a form's seed. *)
let drawn ~pp seeded forms =
  let open Gen in
  with_pp pp
    (let* form = of_list forms in
     let+ seed = int_range 0 999 in
     seeded form seed)

let form n shape x y = { n; shape; x; y; seed = 0 }

(* Windows of each kind, and [x] whole, over each set: [x] whole beside [y] cut
   inside a row, even, uneven over three, an empty window over four, the mesh,
   no element, and two vectors. *)
let forms =
  [
    form 3 [| 3; 2 |] On (Split 1);
    form 2 [| 4; 3 |] (Split 0) On;
    form 3 [| 5; 2 |] (Split 0) (Split 0);
    form 4 [| 2; 3 |] (Split 0) (Device 1);
    form 4 [| 4; 4 |] (Mesh (0, 1)) On;
    form 4 [| 4; 2 |] (Mesh (1, 0)) (Mesh (0, 1));
    form 2 [| 0; 3 |] (Split 0) On;
    form 3 [| 7 |] (Split 0) (Device 2);
    form 2 [| 3 |] (Device 1) (Split 0);
  ]

let cases = drawn ~pp:pp_case (fun c seed -> { c with seed }) forms
let matrices = List.filter (fun c -> Array.length c.shape = 2) forms
let matrix_cases = drawn ~pp:pp_case (fun c seed -> { c with seed }) matrices

let cover_windows c =
  let cut_axis = function
    | Split a -> Some a
    | Mesh (a, _) -> Some a
    | On | Device _ -> None
  in
  match cut_axis c.x with
  | None -> cover "x whole" true
  | Some a ->
      let e = c.shape.(a) in
      cover "an empty window" (e < c.n);
      cover "uneven windows" (e mod c.n <> 0 && e > c.n);
      cover "no element" (e = 0);
      cover "even windows" (e mod c.n = 0 && e > 0)

(* Elementwise functions are exact, so a compiled call gives eager's bits. *)
let elementwise set c =
  cover_windows c;
  cover "a mesh" (match c.x with Mesh _ -> true | _ -> false);
  cover "three devices" (c.n = 3);
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let y = Nx.place (at set c.y) (value ~seed:(c.seed + 1) c.shape) in
  let f x y = Nx.maximum (Nx.mul x y) (Nx.sub x (Nx.neg y)) in
  let eager = outcome (fun () -> f x y) in
  let jit = compiled_as set (form_key "elementwise" c) f x y in
  match (eager, jit) with
  | Value e, Value j ->
      equal ~msg:"placement" (placement ()) (Nx.placement e) (Nx.placement j);
      equal bits_t (bits e) (bits j)
  | _ -> equal (outcome_t bits_t) (omap bits eager) (omap bits jit)

(* A sum over each axis, cut or not, and over all of them, within twice the
   bound of each. *)
let folds set c =
  cover_windows c;
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let rank = Array.length c.shape in
  let all = List.init rank Fun.id in
  let axes = List.map (fun a -> [ a ]) all @ [ all ] in
  let named =
    List.map
      (fun axes ->
        ( String.concat "," (List.map string_of_int axes),
          fun x -> Nx.sum ~axes x ))
      axes
  in
  let check axes (_, eager, jit) =
    match (eager, jit) with
    | Value eager, Value jit ->
        let n = List.fold_left (fun k a -> k * c.shape.(a)) 1 axes in
        let mass =
          Nx.sum ~axes (Nx.abs (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)))
        in
        within ~bound:(Nx.mul_s mass (2. *. gamma n)) eager jit
    | e, j -> equal (outcome_t bits_t) (omap bits e) (omap bits j)
  in
  List.iter2 check axes (each_compiled set (form_key "sums" c) named x)

(* A matrix product with each operand cut along either axis or whole, within
   twice the bound of each. *)
let matmul set c =
  match c.shape with
  | [| rows; inner |] -> (
      let cols = 3 in
      let a = Nx.place (at set c.x) (value ~seed:c.seed [| rows; inner |]) in
      let b =
        Nx.place (at set c.y) (value ~seed:(c.seed + 1) [| inner; cols |])
      in
      cover "a cut along k" (c.x = Split 1 || c.y = Split 0);
      cover "a cut along rows" (c.x = Split 0);
      let f a b = Nx.matmul a b in
      let eager = outcome (fun () -> f a b) in
      match (eager, compiled_as set (form_key "matmul" c) f a b) with
      | Value e, Value j ->
          let host x = Nx.abs (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) in
          let mass = Nx.matmul (host a) (host b) in
          within ~bound:(Nx.mul_s mass (2. *. product (inner + 1))) e j
      | e, j -> equal (outcome_t bits_t) (omap bits e) (omap bits j))
  | _ -> invalid_arg "a matrix product of a vector"

(* An expert product of an MXFP4 weight cut along [k], its scales cut with
   its codes where the devices divide its blocks and whole on each device
   otherwise, beside an input whole or cut alike: within twice the bound of
   each, and the same bits on a second compiled call. *)

type experts = {
  devices : int;
  e : int;
  outs : int;
  blocks : int;
  ids : int array;
  x_cut : bool;
}

let pp_experts ppf c =
  Format.fprintf ppf "%d devices, %d experts of %d by %d blocks, ids [%s]%s"
    c.devices c.e c.outs c.blocks
    (String.concat "; " (Array.to_list (Array.map string_of_int c.ids)))
    (if c.x_cut then ", x cut alike" else "")

(* Three devices over three blocks, an input cut alike and an id below the
   range; scales whole over four devices with no position; scales cut over
   two. *)
let expert_examples =
  [
    {
      devices = 3;
      e = 2;
      outs = 2;
      blocks = 3;
      ids = [| 1; -1; 0 |];
      x_cut = true;
    };
    { devices = 4; e = 3; outs = 1; blocks = 1; ids = [||]; x_cut = false };
    {
      devices = 2;
      e = 2;
      outs = 3;
      blocks = 2;
      ids = [| 0; 2; 1 |];
      x_cut = false;
    };
  ]

(* An example's form, with drawn ids, in range and out of it: the ids are an
   argument, so each form compiles once. *)
let experts_cases =
  let open Gen in
  with_pp pp_experts
    (let* c = of_list expert_examples in
     let+ ids =
       array ~size:(constant (Array.length c.ids)) (int_range (-1) c.e)
     in
     { c with ids })

let expert_product set c =
  let k = 32 * c.blocks and p = Array.length c.ids in
  cover "scales whole" (c.blocks mod c.devices <> 0);
  cover "scales cut with the codes" (c.blocks mod c.devices = 0);
  cover "x cut alike" c.x_cut;
  cover "three devices" (c.devices = 3);
  cover "no position" (p = 0);
  let shape = [| c.e; c.outs; k / 2 |] in
  let bytes = Array.fold_left ( * ) 1 shape in
  let codes =
    Nx.create Nx.uint8 shape (Array.init bytes (fun i -> i * 37 mod 256))
  in
  let scales =
    Nx.init Nx.uint8 [| c.e; c.outs; c.blocks |] (fun i ->
        118 + (Array.fold_left ( + ) 0 i mod 19))
  in
  let ids = Nx.create Nx.int64 [| p |] (Array.map Int64.of_int c.ids) in
  let x = value [| p; k |] in
  let cut = at set (Split 2) in
  let scales_at = if c.blocks mod c.devices = 0 then cut else at set On in
  let x_at = at set (if c.x_cut then Split 1 else On) in
  let args =
    ( (Nx.place cut codes, Nx.place scales_at scales),
      (Nx.place (at set On) ids, Nx.place x_at x) )
  in
  let f (codes, scales) (ids, x) =
    Nx_quant.apply_experts ~ids (Nx_quant.mxfp4 ~scales codes) x
  in
  let step =
    Rune.jit
      T.(pair tensor tensor @-> pair tensor tensor @-> returns tensor)
      f
  in
  let eager = f (fst args) (snd args) in
  let before = Rune.evaluations () in
  let jit = step (fst args) (snd args) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  (* Each row's magnitudes: the codes without their sign bits by [|x|],
     summed at float64, whose values are exact. *)
  let magnitudes = Nx.bitwise_and codes (Nx.scalar_like codes 0x77) in
  let mass =
    Nx_quant.apply_experts ~ids
      (Nx_quant.mxfp4 ~scales magnitudes)
      (Nx.abs (Nx.cast Nx.float64 x))
  in
  within ~bound:(Nx.mul_s mass (2. *. product (k + 1))) eager jit;
  equal ~msg:"a second compiled call" bits_t (bits jit)
    (bits (step (fst args) (snd args)))

(* Quantised products

   [Nx_quant.apply] compiled, at each format and each input dtype, its weight
   on one device of the set, whole on each device or cut along its rows, under
   a vector or rows of [x]: eager and compiled are each within the distance
   {!Quants.reference} states of its float64 product of [x] with the weight's
   values: {!Nx.contract}'s bound [γ(k + 1, 2u) Σ|x||v|] in the accumulator,
   float64's for a float64 [x], the reference's own, and half an ulp of
   [x]'s dtype where it rounds into it. *)

type input = X : (float, 'b) Nx.dtype -> input

(* Where the weight lies: on one device, whole on each, or cut along its
   rows. *)
type lies = One | Whole | Rows

let inputs = [ X Nx.float32; X Nx.bfloat16; X Nx.float16; X Nx.float64 ]
let input_name (X dt) = Nx_array.Dtype.name dt

type quant_case = {
  qn : int;
  format : Quants.format;
  input : input;
  rows : int;
  blocks : int;
  m : int option;
  lies : lies;
  qseed : int;
}

let pp_quant_case ppf c =
  Format.fprintf ppf "%d devices, %s by %s, %d rows of %d blocks, %s%s" c.qn
    (Quants.name c.format) (input_name c.input) c.rows c.blocks
    (match c.m with None -> "a vector" | Some m -> Printf.sprintf "%d rows" m)
    (match c.lies with
    | One -> ", the weight on one device"
    | Whole -> ", the weight whole on each device"
    | Rows -> ", the weight cut along its rows");
  Format.fprintf ppf ", seed %d" c.qseed

(* An edge of the shapes, one for each format in turn: an x of no row, of one
   row, of three rows, and a weight of fewer rows than devices, cut along them,
   a vector or two rows by it. *)
let quant_edge i format =
  let at qn input rows m lies =
    { qn; format; input; rows; blocks = 1; m; lies; qseed = 5 }
  in
  match i mod 5 with
  | 0 -> at 2 (X Nx.float32) 3 (Some 0) Rows
  | 1 -> at 3 (X Nx.bfloat16) 3 (Some 1) Rows
  | 2 -> at 4 (X Nx.float16) 3 (Some 3) Whole
  | 3 -> at 4 (X Nx.float64) 1 None Rows
  | _ -> at 3 (X Nx.float32) 2 (Some 2) Rows

(* Every format at every input dtype, each once, and each format's vector by its
   weight cut along its rows and whole on each of two devices. *)
let quant_shapes =
  List.concat_map
    (fun format ->
      let vector lies =
        {
          qn = 2;
          format;
          input = X Nx.float32;
          rows = 3;
          blocks = 1;
          m = None;
          lies;
          qseed = 3;
        }
      in
      vector Rows :: vector Whole
      :: List.mapi
           (fun i input ->
             {
               qn = 2 + (i mod 3);
               format;
               input;
               rows = 3;
               blocks = 2;
               m = (if i = 0 then None else Some 2);
               lies = List.nth [ One; Rows; Whole; Rows ] i;
               qseed = 3;
             })
           inputs)
    Quants.formats

(* The shapes and an edge of them for each format ({!quant_edge}). *)
let quant_examples = List.mapi quant_edge Quants.formats @ quant_shapes

(* An example's form, its format, input dtype, shapes and placements, with drawn
   elements of [x]. *)
let quant_cases =
  drawn ~pp:pp_quant_case (fun c qseed -> { c with qseed }) quant_examples

let quant_covers c =
  cover
    (Printf.sprintf "%s by %s" (Quants.name c.format) (input_name c.input))
    true;
  let one_row = match c.m with None | Some 1 -> true | Some _ -> false in
  cover "a weight on one device" (c.lies = One);
  cover "a weight whole on each device" (c.lies = Whole);
  cover "a weight cut along its rows" (c.lies = Rows);
  cover "an x of no row" (c.m = Some 0);
  cover "a weight of fewer rows than devices, cut along them"
    (c.rows < c.qn && c.lies = Rows);
  cover "one row of x by a weight cut along its rows" (one_row && c.lies = Rows);
  cover "one row of x by a weight whole on each device"
    (one_row && c.lies = Whole)

(* [c]'s product on [set]: its eager result read ({!read}), the call of the
   compiled one, and the float64 reference and its distance. *)
let quant_call set c =
  let (X dt) = c.input in
  let k = c.blocks * Quants.block_values c.format in
  let w = Quants.weight c.format ~rows:c.rows ~blocks:c.blocks in
  let shape = match c.m with None -> [| k |] | Some m -> [| m; k |] in
  let x = Nx.cast dt (value ~seed:c.qseed shape) in
  let w_at, x_at =
    match c.lies with
    | One -> (Device 1, Device 1)
    | Whole -> (On, On)
    | Rows -> (Split 0, On)
  in
  let wp = Nx_quant.place (at set w_at) w in
  let xp = Nx.place (at set x_at) x in
  let f x = Nx_quant.apply wp x in
  let exact, side = Quants.reference x w in
  ( read (f xp),
    Batch.call T.tensor xp T.tensor f read,
    (Nx.to_array exact, Nx.to_array side) )

(* Eager and compiled are each within the reference's distance of it, and within
   twice that of each other. *)
let quant_check (eager, jit, (exact, side)) =
  let near msg (_, v) =
    Array.iteri
      (fun i e ->
        less
          ~msg:(Printf.sprintf "%s at %d" msg i)
          float_exact
          ~than:(side.(i) +. Float.min_float)
          (Float.abs (v.(i) -. e)))
      exact
  in
  near "eager" eager;
  near "compiled" jit;
  within_read ~bound:(Array.map (fun b -> 2. *. b) side) eager jit

(* The examples over each set compile eight to a program ({!Batch}), the checks'
   data kept by example. *)
let quant_data = ref []

let quant_tables =
  List.map
    (fun n ->
      let rows = List.filter (fun c -> c.qn = n) quant_examples in
      let table =
        lazy
          (over_set n
             {
               at_set =
                 (fun set ->
                   Batch.table ~per:8
                     (fun c ->
                       let eager, call, reference = quant_call set c in
                       quant_data := (c, (eager, reference)) :: !quant_data;
                       call)
                     rows);
             })
      in
      (n, table))
    [ 2; 3; 4 ]

let quant_product c =
  Compiled.here ();
  quant_covers c;
  match List.assq_opt c (Lazy.force (List.assoc c.qn quant_tables)) with
  | Some jit ->
      let jit = jit () in
      let eager, reference = List.assq c !quant_data in
      quant_check (eager, jit, reference)
  | None ->
      over_set c.qn
        {
          at_set =
            (fun set ->
              let eager, call, reference = quant_call set c in
              let jit = List.hd (Batch.run [ call ]) in
              quant_check (eager, jit, reference));
        }

(* A broadcast of a vector against a batch cut across the devices, and its sum,
   as a bias and a loss read them. *)
let biased set c =
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let last = c.shape.(Array.length c.shape - 1) in
  let b = Nx.place (at set On) (value ~seed:(c.seed + 2) [| last |]) in
  let f x b = Nx.add x b in
  let eager = outcome (fun () -> f x b) in
  let jit = compiled_as set (form_key "biased" c) f x b in
  equal (outcome_t bits_t) (omap bits eager) (omap bits jit)

(* Functions that read their coordinates over cut values, exact, so that a
   compiled call gives eager's bits: each device's loop reads its window's
   start, which its call passes. *)
let coordinates set c =
  cover_windows c;
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let same (name, eager, jit) =
    match (eager, jit) with
    | Value e, Value j ->
        equal ~msg:(name ^ " placement") (placement ()) (Nx.placement e)
          (Nx.placement j);
        equal ~msg:name bits_t (bits e) (bits j)
    | _ -> equal ~msg:name (outcome_t bits_t) (omap bits eager) (omap bits jit)
  in
  let rank = Array.length c.shape in
  let argmax a =
    ( Printf.sprintf "argmax along %d" a,
      fun x -> Nx.cast f32 (Nx.argmax ~axis:a x) )
  in
  let eye x =
    Nx.add x (Nx.eye_at ~m:c.shape.(1) (Nx.placement x) f32 c.shape.(0))
  in
  let named =
    List.map argmax (List.init rank Fun.id)
    @ if rank = 2 then [ ("tril", fun x -> Nx.tril x); ("eye", eye) ] else []
  in
  List.iter same (each_compiled set (form_key "coordinates" c) named x)

(* Values computed from constants

   A value the program computes from constants alone, stored before the kernels
   that read it, is read on each device: the shifts that unpack a sub-byte
   bitcast, and a table of [exp2] along an axis, as a rotary embedding reads its
   angles. Over a weight whole on each device or cut along its rows, a compiled
   call computes no call evaluated and gives eager's placement, bit for bit
   where its function is exact. *)

type packing = U4 | I4 | I8

let pp_packing ppf p =
  Format.pp_print_string ppf
    (match p with U4 -> "uint4" | I4 -> "int4" | I8 -> "int8")

(* The bytes [w] as elements of [p], each row's elements along one axis, at
   float32. *)
let decode p w =
  let rows = Nx.dim 0 w and cols = Nx.dim 1 w in
  let wide dt = Nx.reshape [| rows; 2 * cols |] (Nx.bitcast dt w) in
  match p with
  | U4 -> Nx.cast f32 (wide Nx.uint4)
  | I4 -> Nx.cast f32 (wide Nx.int4)
  | I8 -> Nx.cast f32 (Nx.bitcast Nx.int8 w)

(* A sum of each row of the decoded bytes and their product with a vector of
   small integers: exact, since every partial sum is an integer below
   [2^24]. *)
let decoded set ~packing ~whole =
  let rows = 3 and cols = 256 in
  let bytes =
    Nx.create Nx.uint8 [| rows; cols |]
      (Array.init (rows * cols) (fun i -> ((i * 37) + 11) mod 256))
  in
  let w = Nx.place (at set (if whole then On else Split 0)) bytes in
  let k = Nx.dim 1 (decode packing bytes) in
  let x =
    Nx.place (at set On)
      (Nx.create f32 [| k |]
         (Array.init k (fun i -> float_of_int ((i mod 7) - 3))))
  in
  let read y =
    (Format.asprintf "%a" Nx.Placement.pp (Nx.placement y), bits y)
  in
  let same name f =
    let name =
      Format.asprintf "%s of %a, %s" name pp_packing packing
        (if whole then "whole" else "cut")
    in
    let call =
      Batch.call
        T.(pair tensor tensor)
        (w, x) T.tensor
        (fun (w, x) -> f w x)
        read
    in
    (name, read (f w x), call)
  in
  [
    same "a sum" (fun w _ -> Nx.sum ~axes:[ 1 ] (decode packing w));
    same "a product" (fun w x -> Nx.matmul (decode packing w) x);
  ]

(* Every packing, whole and cut, compiled as one program ({!Batch}): each gives
   eager's placement and bits. *)
let decodes n =
  over n
    {
      law =
        (fun set ->
          let rows =
            List.concat_map
              (fun packing ->
                List.concat_map
                  (fun whole -> decoded set ~packing ~whole)
                  [ true; false ])
              [ U4; I4; I8 ]
          in
          let got = Batch.run (List.map (fun (_, _, c) -> c) rows) in
          List.iter2
            (fun (name, eager, _) jit ->
              equal ~msg:name (pair string bits_t) eager jit)
            rows got);
    }

(* A table of [f j] along each row of [x], summed against it, for [f] [exp2]
   or [sin]: each side is within [f]'s 2 ulps of the exact table, nx's bound,
   which compiled calls keep, and [γ(4)] of its sum, so the two lie within
   twice that bound of each other. *)
let table set ~whole =
  let x = Nx.place (at set (if whole then On else Split 0)) (value [| 5; 4 |]) in
  let check name f f64 =
    let g x _ =
      Nx.sum ~axes:[ 1 ] (Nx.mul x (f (Nx.arange_at (Nx.beside x) f32 0 4 1)))
    in
    let eager = g x x in
    match compiled g x x with
    | Value jit ->
        let host = Nx.abs (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) in
        let entries = Nx.abs (f64 (Nx.arange Nx.float64 0 4 1)) in
        let mass = Nx.sum ~axes:[ 1 ] (Nx.mul host entries) in
        let ulps = 2. *. ldexp 1. (-23) in
        within ~bound:(Nx.mul_s mass (2. *. (ulps +. gamma 4))) eager jit
    | Raised m -> fail (name ^ ": " ^ m)
  in
  check "exp2" Nx.exp2 Nx.exp2;
  check "sin" Nx.sin Nx.sin

(* [Nx_quant.apply] of a Q4_K or Q6_K weight to a vector, the weight whole on
   each device or cut along its rows: within twice the bound of each side, the
   decoded weight's products with [x] summed at float32. *)
let quant_vector set ~q6 ~whole =
  let rows = 3 and size = if q6 then 210 else 144 in
  let b = Array.init (rows * size) (fun i -> ((i * 37) + (i / 7)) mod 256) in
  (* Each block's float16 fields of either sign in [2^-9, 2^-4). *)
  List.iter
    (fun o ->
      for j = 0 to rows - 1 do
        b.((j * size) + o + 1) <- (0x18 + j) lor (j mod 2 * 0x80)
      done)
    (if q6 then [ 208 ] else [ 0; 2 ]);
  let bytes = Nx.create Nx.uint8 [| rows; size |] b in
  let w = if q6 then Nx_quant.q6_k bytes else Nx_quant.q4_k bytes in
  let wp = Nx_quant.place (at set (if whole then On else Split 0)) w in
  let x = value ~seed:3 [| 256 |] in
  let xp = Nx.place (at set On) x in
  let f x _ = Nx_quant.apply wp x in
  let eager = f xp xp in
  match compiled f xp xp with
  | Value jit ->
      let v = Nx.abs (Nx_quant.dequant Nx.float64 w) in
      let mass =
        Nx.matmul (Nx.abs (Nx.cast Nx.float64 x)) (Nx.matrix_transpose v)
      in
      within ~bound:(Nx.mul_s mass (2. *. gamma 257)) eager jit
  | Raised m -> fail m

(* [Nx_quant.apply_experts] of a Q4_K stack of 4 experts, whole on each device
   or cut along its experts, by fewer rows than experts, one out of range, or by
   more: within twice the bound of each side, the rows' products with their
   experts' values summed at float32. *)
let quant_routed set ~few ~whole =
  let e = 4 and n = 3 and size = 144 in
  let rows = e * n in
  let b = Array.init (rows * size) (fun i -> ((i * 37) + (i / 7)) mod 256) in
  (* Each block's float16 fields of either sign in [2^-9, 2^-4). *)
  List.iter
    (fun o ->
      for j = 0 to rows - 1 do
        b.((j * size) + o + 1) <- (0x18 + j) lor (j mod 2 * 0x80)
      done)
    [ 0; 2 ];
  let w = Nx_quant.q4_k (Nx.create Nx.uint8 [| e; n; size |] b) in
  let wp = Nx_quant.place (at set (if whole then On else Split 0)) w in
  let id =
    if few then [| 2L; -1L; 0L |] else [| 2L; 0L; 4L; 2L; 1L; 3L; 2L |]
  in
  let p = Array.length id in
  let ids = Nx.create Nx.int64 [| p |] id in
  let x = value ~seed:3 [| p; 256 |] in
  let f ids x = Nx_quant.apply_experts ~ids wp x in
  let on t = Nx.place (at set On) t in
  let eager = f (on ids) (on x) in
  match compiled f (on ids) (on x) with
  | Value jit ->
      let v = Nx.take ~axis:0 ids (Nx.abs (Nx_quant.dequant Nx.float64 w)) in
      let rows = Nx.reshape [| p; 1; 256 |] (Nx.abs (Nx.cast Nx.float64 x)) in
      let mass =
        Nx.reshape [| p; n |] (Nx.matmul rows (Nx.matrix_transpose v))
      in
      within ~bound:(Nx.mul_s mass (2. *. product 257)) eager jit
  | Raised m -> fail m

(* Gradients

   The gradient of a loss over a batch cut across the devices, under jit, lies
   where eager's does, within its error. *)

let grads set rows =
  let x = Nx.place (at set (Split 0)) (value [| rows; 4 |]) in
  let w = Nx.place (at set On) (value ~seed:1 [| 4; 3 |]) in
  let loss x w = Nx.sum (Nx.tanh (Nx.matmul x w)) in
  let g x w = Rune.grad' (loss x) w in
  let eager = g x w in
  let jit = compiled g x w in
  match jit with
  | Value jit ->
      (* [g = xᵀ (1 - t²)] for [t = tanh (x w)]: [x w] is within
         [γ(5, 2u) |x| |w|], which moves [1 - t²] by twice that at most; [t]'s
         2 ulps, nx's bound, which a compiled call keeps, move it by 4 [u],
         its square and difference by 2 [u] more; the product with [xᵀ] adds
         [γ(rows + 1, 2u)]. Eager and compiled each hold the bound. *)
      let host x = Nx.abs (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) in
      let ax = host x in
      let u = ldexp 1. (-24) in
      let term =
        Nx.add_s
          (Nx.mul_s (Nx.matmul ax (host w)) (2. *. product 5))
          ((6. *. u) +. product (rows + 1))
      in
      let bound = Nx.mul_s (Nx.matmul (Nx.transpose ax) term) 2. in
      within ~bound eager jit
  | r -> equal (outcome_t bits_t) (Value (bits eager)) (omap bits r)

(* Eigenvalues

   [Nx.eigvalsh] and [Nx.svdvals] of a batch of symmetric 6 x 6 matrices cut
   along the batch: a diagonal matrix, which takes no sweep, one with NaN, and
   uniform and graded ones, which take several, so that each device's sweeps
   stop apart. The values lie where eager's do, each within the bound rune.mli
   states, the eigenvalues [γ(16 (R + n)) ‖a‖_F] with [R] at most 8 sweeps of
   5 rounds, and eager's own [γ(16 n) ‖a‖_F]; the failing matrix's alone are
   NaN. *)
let eigh_batch set =
  let n = 6 in
  let entry k i j =
    let i, j = (max i j, min i j) in
    let s = sin (float_of_int ((k * 7919) + (i * n) + j + 1)) in
    match k with
    | 0 -> if i = j then s else 0.
    | 1 -> if i = 2 && j = 1 then Float.nan else s
    | 2 -> s
    | _ -> if i = j then 10. ** float_of_int (-i) else 1e-3 *. s
  in
  let data =
    Array.init (4 * n * n) (fun e ->
        entry (e / (n * n)) (e / n mod n) (e mod n))
  in
  let x = Nx.place (at set (Split 0)) (Nx.create f32 [| 4; n; n |] data) in
  let eager = Nx.eigvalsh f32 x in
  let before = Rune.evaluations () in
  let jit = Rune.jit T.(tensor @-> returns tensor) (Nx.eigvalsh f32) x in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  let norm k =
    let s = ref 0. in
    for i = 0 to n - 1 do
      for j = 0 to n - 1 do
        let v = entry k i j in
        if not (Float.is_nan v) then s := !s +. (v *. v)
      done
    done;
    Float.sqrt !s
  in
  let tol k = (gamma (16 * (40 + n)) +. gamma (16 * n)) *. norm k in
  let bound =
    Nx.create Nx.float64 [| 4; n |] (Array.init (4 * n) (fun e -> tol (e / n)))
  in
  within ~bound eager jit;
  (* The singular values, of a symmetric matrix its eigenvalues' magnitudes,
     within three [g = γ(8 k (p (p + 6) + 8 R))] of the norm, [R] at most 10
     sweeps of 5 rounds, and eager's own [γ(16 p + 100)]. *)
  let eager = Nx.svdvals f32 x in
  let before = Rune.evaluations () in
  let jit = Rune.jit T.(tensor @-> returns tensor) (Nx.svdvals f32) x in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  let g = gamma (8 * n * ((n * (n + 6)) + (8 * 50))) in
  let tol k = ((3. *. g) +. gamma ((16 * n) + 100)) *. norm k in
  let bound =
    Nx.create Nx.float64 [| 4; n |] (Array.init (4 * n) (fun e -> tol (e / n)))
  in
  within ~bound eager jit

(* Loops

   A scan over a carry cut across the devices, reading rows of values cut along
   their rows' axes or along the rows themselves, and an iterate whose stop
   reads a fold over a cut axis compile, and give eager's placements and bits:
   their steps are exact. Rows cut along axis 0 raise as eagerly. A step that
   gives the carry another placement evaluates. *)

type loop_case = {
  ln : int;
  lshape : int array;
  carry : cut;
  rows : cut;
  lseed : int;
}

let pp_loop_case ppf c =
  Format.fprintf ppf "%d devices, shape %a, carry %a, rows %a, seed %d" c.ln
    Operand.pp_shape c.lshape pp_cut c.carry pp_cut c.rows c.lseed

let loop_form ln lshape carry rows = { ln; lshape; carry; rows; lseed = 0 }

(* A carry cut along each of its axes beside rows cut inside a row, alike or
   not; rows cut along the rows; the mesh; a carry on one device or whole; a
   carry of no element and of one. *)
let loop_forms =
  [
    loop_form 2 [| 4 |] (Split 0) (Split 1);
    loop_form 3 [| 5; 2 |] (Split 1) (Split 2);
    loop_form 3 [| 5; 2 |] (Split 0) (Split 2);
    loop_form 3 [| 5; 2 |] (Split 1) (Split 0);
    loop_form 4 [| 2; 3 |] (Mesh (0, 1)) (Split 1);
    loop_form 4 [| 3 |] (Split 0) (Mesh (0, 1));
    loop_form 2 [| 3 |] (Device 1) (Device 1);
    loop_form 3 [| 0 |] (Split 0) (Split 1);
    loop_form 2 [| 1 |] On (Split 1);
  ]

let seeded_loop c lseed = { c with lseed }
let loop_cases = drawn ~pp:pp_loop_case seeded_loop loop_forms

(* [f] under jit over [x] and [y], compiled, computing no call evaluated,
   where [compiles]. *)
let jit_pair ~compiles f x y =
  let before = Rune.evaluations () in
  let s = T.(tensor @-> tensor @-> returns (pair tensor tensor)) in
  let r = outcome (fun () -> Rune.jit s f x y) in
  if compiles then begin
    Compiled.here ();
    equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before)
  end;
  r

(* [jit_pair] of the function [set] keeps under [key]. *)
let jit_pair_as set key ~compiles f x y =
  let s = T.(tensor @-> tensor @-> returns (pair tensor tensor)) in
  let g = kept set.pairs key (fun () -> Rune.jit s f) in
  let before = Rune.evaluations () in
  let r = outcome (fun () -> g x y) in
  if compiles then begin
    Compiled.here ();
    equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before)
  end;
  r

let same_pair eager jit =
  match (eager, jit) with
  | Value (a, b), Value (a', b') ->
      equal ~msg:"carry placement" (placement ()) (Nx.placement a)
        (Nx.placement a');
      equal ~msg:"rows placement" (placement ()) (Nx.placement b)
        (Nx.placement b');
      equal ~msg:"carry" bits_t (bits a) (bits a');
      equal ~msg:"rows" bits_t (bits b) (bits b')
  | Raised m, Raised m' -> equal string m m'
  | Value _, Raised m -> fail ("compiled raised: " ^ m)
  | Raised m, Value _ -> fail ("eager raised: " ^ m)

let carry_cut c = match c.carry with Split _ | Mesh _ -> true | _ -> false

let row_count = 3

let along_rows c =
  match c.rows with
  | Split 0 -> true
  | Mesh (a, b) -> a = 0 || b = 0
  | Split _ | On | Device _ -> false

let scanned set c =
  cover "carry cut" (carry_cut c);
  cover "rows cut along the rows" (along_rows c);
  cover "rows cut inside a row"
    (match c.rows with Split a -> a > 0 | _ -> false);
  let x = Nx.place (at set c.carry) (value ~seed:c.lseed c.lshape) in
  let xs =
    Nx.place (at set c.rows)
      (value ~seed:(c.lseed + 1) (Array.append [| row_count |] c.lshape))
  in
  let step carry row =
    let carry =
      Nx.maximum (Nx.mul carry row) (Nx.sub carry (Nx.mul_s row 0.5))
    in
    (carry, Nx.add carry row)
  in
  let f x xs = Rune.scan' step ~init:x xs in
  let eager = outcome (fun () -> f x xs) in
  let kept =
    match eager with
    | Value (y, _) -> Nx.Placement.equal (Nx.placement y) (Nx.placement x)
    | Raised _ -> false
  in
  cover "the step keeps the carry's placement" kept;
  let compiles = kept in
  cover "compiled over a cut carry" (compiles && carry_cut c);
  let key = Format.asprintf "scan, %a" pp_loop_case { c with lseed = 0 } in
  same_pair eager (jit_pair_as set key ~compiles f x xs)

(* A scan whose step reads the coordinates of its carry, cut along either
   axis over three devices, one window uneven, gives eager's bits: each
   device's step reads its window's start. *)
let coordinate_scan set =
  List.iter
    (fun a ->
      let x = Nx.place (at set (Split a)) (value [| 7; 4 |]) in
      let xs =
        Nx.place (at set (Split (a + 1))) (value ~seed:1 [| row_count; 7; 4 |])
      in
      let step carry row =
        let peak = Nx.argmax ~axis:a ~keepdims:true carry in
        let carry = Nx.add (Nx.tril (Nx.mul carry row)) (Nx.cast f32 peak) in
        (carry, Nx.add carry row)
      in
      let f x xs = Rune.scan' step ~init:x xs in
      same_pair (outcome (fun () -> f x xs)) (jit_pair ~compiles:true f x xs))
    [ 0; 1 ]

(* A batch of one

   A batch of one cut across the devices, read by the operations a
   data-parallel step makes, computes where a batch of two does, the host's
   values, compiled as eagerly, and lies where a batch of two does: a mean
   over it on every device. A scan over rows cut along their batch axis,
   which eager computation reads by [Nx.get], runs at a batch of one and
   compiles. *)

type batched = Rows_at of int | Squeezed | Unsqueezed | Added | Product | Mean

let pp_batched ppf = function
  | Rows_at t -> Format.fprintf ppf "get [%d] of [3; n; f] split 1" t
  | Squeezed -> Format.pp_print_string ppf "squeeze [1] of [n; 1; f] split 0"
  | Unsqueezed -> Format.pp_print_string ppf "unsqueeze [1] of [n; f] split 0"
  | Added -> Format.pp_print_string ppf "[n; f] split 0 + [f] on every device"
  | Product ->
      Format.pp_print_string ppf "[n; f] split 0 @ [f; 3] on every device"
  | Mean -> Format.pp_print_string ppf "mean over [n; f] split 0's batch"

let batched op x w =
  match op with
  | Rows_at t -> Nx.get [ t ] x
  | Squeezed -> Nx.squeeze ~axes:[ 1 ] x
  | Unsqueezed -> Nx.unsqueeze ~axes:[ 1 ] x
  | Added -> Nx.add x w
  | Product -> Nx.matmul x w
  | Mean -> Nx.mean ~axes:[ 0 ] x

(* Every operation, and each's result among the arguments of {!batched_all}:
   rows [3; n; f], a batch [n; 1; f], a batch [n; f], a vector [f] and a matrix
   [f; 3]. *)
let every_batched =
  [
    Rows_at 0; Rows_at 1; Rows_at 2; Squeezed; Unsqueezed; Added; Product; Mean;
  ]

let batched_all op = function
  | [ rows; batch1; batch; w; m ] -> (
      match op with
      | Rows_at _ -> batched op rows w
      | Squeezed -> batched op batch1 w
      | Product -> batched op batch m
      | Unsqueezed | Added | Mean -> batched op batch w)
  | _ -> invalid_arg "the operations' five arguments"

(* The host value of [s] counting from [0] in C order: sums and products of
   its elements are exact. *)
let iota s =
  Nx.create f32 s (Array.init (Array.fold_left ( * ) 1 s) float_of_int)

let batch_of_one (type d) (set : d set) (op, f) =
  let lies = ref None in
  let index =
    let rec go i = function
      | o :: _ when o = op -> i
      | _ :: os -> go (i + 1) os
      | [] -> invalid_arg "an operation"
    in
    go 0 every_batched
  in
  List.iter
    (fun n ->
      let xh, axis =
        match op with
        | Rows_at _ -> (iota [| 3; n; f |], 1)
        | Squeezed -> (iota [| n; 1; f |], 0)
        | Unsqueezed | Added | Product | Mean -> (iota [| n; f |], 0)
      in
      let wh = match op with Product -> iota [| f; 3 |] | _ -> iota [| f |] in
      let x = Nx.place (at set (Split axis)) xh
      and w = Nx.place (at set On) wh in
      let msg = Printf.sprintf "a batch of %d" n in
      let eager = batched op x w in
      equal ~msg bits_t (bits (batched op xh wh)) (bits eager);
      (match !lies with
      | None -> lies := Some (Nx.placement eager)
      | Some two ->
          equal ~msg:"where a batch of one lies" (placement ()) two
            (Nx.placement eager));
      (match op with
      | Mean ->
          equal ~msg:"the mean lies on every device" (placement ()) (at set On)
            (Nx.placement eager)
      | Rows_at _ | Squeezed | Unsqueezed | Added | Product -> ());
      (* Every operation's program at [f] and [n] is one: their results share no
         intermediate value. *)
      let split axis s = Nx.place (at set (Split axis)) (iota s) in
      let every =
        [
          split 1 [| 3; n; f |];
          split 0 [| n; 1; f |];
          split 0 [| n; f |];
          Nx.place (at set On) (iota [| f |]);
          Nx.place (at set On) (iota [| f; 3 |]);
        ]
      in
      let key = Printf.sprintf "every operation, f %d, n %d" f n in
      let fs = List.map batched_all every_batched in
      let jit =
        match compiled_all set key fs every with
        | Some rs -> Value (List.nth rs index)
        | None ->
            let key = Format.asprintf "%a, f %d, n %d" pp_batched op f n in
            compiled_as set key (batched op) x w
      in
      match jit with
      | Value jit ->
          equal ~msg:"compiled placement" (placement ()) (Nx.placement eager)
            (Nx.placement jit);
          equal ~msg:"compiled" bits_t (bits eager) (bits jit)
      | Raised m -> fail ("compiled raised: " ^ m))
    [ 2; 1 ]

let batched_cases =
  let open Gen in
  let op =
    one_of
      [
        map (fun t -> Rows_at t) (int_range 0 2);
        of_list [ Squeezed; Unsqueezed; Added; Product; Mean ];
      ]
  in
  (* Features of one element, and of several: each width and batch compiles one
     program, of every operation. *)
  pair op (of_list [ 1; 3 ])
  |> with_pp (fun ppf (op, f) ->
      Format.fprintf ppf "%a, f = %d" pp_batched op f)

(* A scan over rows [3; n; f], or [3; n; f; 1], cut along the batch, beside a
   carry [n; f] or [n; f; 1] cut along it: each row lies where the carry does,
   at a batch of one, beside features of one element too, as at two. *)
let scan_batch_of_one set =
  List.iter
    (fun (n, f, trailing) ->
      let tail = if trailing then [| 1 |] else [||] in
      let carry = Array.append [| n; f |] tail in
      let x = Nx.place (at set (Split 0)) (value carry) in
      let xs =
        Nx.place (at set (Split 1))
          (value ~seed:1 (Array.append [| row_count |] carry))
      in
      let step carry row = (Nx.add (Nx.mul carry row) row, Nx.neg carry) in
      let f x xs = Rune.scan' step ~init:x xs in
      let eager = outcome (fun () -> f x xs) in
      (match eager with
      | Value (y, _) ->
          equal ~msg:"the carry stays" (placement ()) (Nx.placement x)
            (Nx.placement y)
      | Raised m ->
          fail
            (Format.asprintf "rows %a raised: %s" Operand.pp_shape
               (Nx.shape xs) m));
      same_pair eager (jit_pair ~compiles:true f x xs))
    [
      (2, 4, false);
      (1, 4, false);
      (1, 1, false);
      (2, 1, false);
      (1, 4, true);
      (1, 1, true);
    ]

(* Bytes copied between devices by [run]. *)
let moved_bytes run =
  let _, events = Rig.Profile.take run in
  List.fold_left
    (fun n -> function
      | Rig.Profile.Copy { src; dst; bytes; _ } when not (Rig.equal src dst) ->
          n + bytes
      | _ -> n)
    0 events

(* A scan whose carry and rows are cut alike copies nothing between devices,
   as eager computation copies nothing. *)
let local_scan set =
  let x = Nx.place (at set (Split 0)) (value [| 6; 2 |]) in
  let xs = Nx.place (at set (Split 1)) (value ~seed:1 [| row_count; 6; 2 |]) in
  let step carry row = (Nx.add (Nx.mul carry row) row, Nx.neg carry) in
  let f x xs = Rune.scan' step ~init:x xs in
  same_pair (Value (f x xs)) (jit_pair ~compiles:true f x xs);
  let s = T.(tensor @-> tensor @-> returns (pair tensor tensor)) in
  let run () = ignore (Nx.to_array (fst (Rune.jit s f x xs))) in
  equal ~msg:"bytes copied" int 0 (moved_bytes run)

(* Values a loop makes itself

   A loop's first value made in the program, a constant, and a step's constant
   output have no device of their own: each piece lies where the values it is
   stored with lie, on any device, the program's or another's. *)

type first = Zeros_like | Placed

type made_case = {
  mn : int;
  row : int array;
  trips : int;
  rows : cut;
  arg : int;
  first : first;
  mseed : int;
}

let pp_made_case ppf c =
  Format.fprintf ppf
    "%d devices, row %a, %d trips, rows %a, argument on %d, %s, seed %d" c.mn
    Operand.pp_shape c.row c.trips pp_cut c.rows c.arg
    (match c.first with Zeros_like -> "zeros_like" | Placed -> "placed")
    c.mseed

(* Rows whole, on one device or cut inside a row. *)
let made_forms =
  let c mn row trips rows arg first =
    { mn; row; trips; rows; arg; first; mseed = 0 }
  in
  [
    (* A cut carry, an empty one, no trips. *)
    c 2 [| 4 |] 3 (Split 1) 0 Placed;
    c 2 [| 4 |] 3 (Split 1) 1 Zeros_like;
    c 3 [| 0 |] 2 (Split 1) 0 Placed;
    c 2 [| 4 |] 0 (Split 1) 1 Placed;
    (* On a device that is not the program's. *)
    c 3 [| 4 |] 2 (Device 2) 0 Placed;
    c 3 [| 4 |] 0 (Device 1) 0 Zeros_like;
    c 2 [| 3 |] 2 On 1 Placed;
    (* The mesh's axes in both orders. *)
    c 4 [| 2; 3 |] 2 (Mesh (1, 2)) 3 Placed;
    c 4 [| 2; 3 |] 1 (Mesh (2, 1)) 0 Zeros_like;
  ]

let made_cases =
  drawn ~pp:pp_made_case (fun c mseed -> { c with mseed }) made_forms

(* A row's placement, where a value of rows lies at [c]. *)
let row_cut = function
  | Split a -> Split (a - 1)
  | Mesh (a, b) -> Mesh (a - 1, b - 1)
  | (On | Device _) as c -> c

let first_of set c like =
  match c.first with
  | Zeros_like when c.trips > 0 -> Nx.zeros_like (like ())
  | Zeros_like | Placed ->
      Nx.place (at set (row_cut c.rows)) (Nx.zeros f32 c.row)

let cover_made c =
  cover "no trips" (c.trips = 0);
  cover "a carry cut across devices"
    (match c.rows with Split _ | Mesh _ -> true | On | Device _ -> false);
  cover "a device that is not the program's"
    (match c.rows with Device k -> k <> c.arg | _ -> false)

(* A scan's first value and its stacked outputs, made in the program, over
   rows of [c.trips], compiled, gives eager's bits and placements. The
   program's device, that of its first argument, need not hold a piece. *)
let scan_made set c =
  cover_made c;
  let arg = Nx.place (at set (Device c.arg)) (value [||]) in
  let rows = value ~seed:c.mseed (Array.append [| c.trips |] c.row) in
  let xs = Nx.place (at set c.rows) rows in
  let f _ xs =
    let init = first_of set c (fun () -> Nx.get [ 0 ] xs) in
    Rune.scan' (fun carry x -> (Nx.add carry x, Nx.zeros_like x)) ~init xs
  in
  let key = Format.asprintf "scan, %a" pp_made_case { c with mseed = 0 } in
  same_pair
    (outcome (fun () -> f arg xs))
    (jit_pair_as set key ~compiles:true f arg xs)

(* An iterate's first value made in the program, its stop a fold of a carry
   that may hold no element, compiled, gives eager's bits and placements. *)
let iterate_made set c =
  cover_made c;
  let row_at = at set (row_cut c.rows) in
  let arg = Nx.place (at set (Device c.arg)) (value [||]) in
  let x = Nx.place row_at (Nx.ones f32 c.row) in
  let elements = Array.fold_left ( * ) 1 c.row in
  let limit = float_of_int (c.trips * elements) in
  let f a x =
    let init =
      match c.first with
      | Zeros_like -> Nx.zeros_like x
      | Placed -> Nx.place row_at (Nx.zeros f32 c.row)
    in
    let until carry = Nx.greater_equal_s (Nx.sum carry) limit in
    (Nx.neg a, Rune.iterate' ~max:(c.trips + 1) ~until (Nx.add x) init)
  in
  let key = Format.asprintf "iterate, %a" pp_made_case { c with mseed = 0 } in
  same_pair
    (outcome (fun () -> f arg x))
    (jit_pair_as set key ~compiles:true f arg x)

(* A scan over rows the program makes, cut inside a row or on one device that
   is not the program's, compiled, gives eager's bits. *)
let rows_made set =
  let check rows =
    let arg = Nx.place (at set (Device 0)) (value [| 2 |]) in
    let row = at set (row_cut rows) in
    let f a _ =
      let xs = Nx.place (at set rows) (Nx.ones f32 [| 3; 6 |]) in
      let init = Nx.place row (Nx.zeros f32 [| 6 |]) in
      let step carry x = (Nx.add carry x, x) in
      (Nx.neg a, fst (Rune.scan' step ~init xs))
    in
    same_pair
      (outcome (fun () -> f arg arg))
      (jit_pair ~compiles:true f arg arg)
  in
  List.iter check [ Split 1; Device 1 ]

(* A step's constant output is stored on its piece's device, and a first value
   made in the program too: no byte moves between devices. *)
let made_local set =
  let xs = Nx.place (at set (Split 1)) (value [| 3; 6 |]) in
  let s = T.(tensor @-> returns (pair tensor tensor)) in
  let f xs =
    let init = Nx.zeros_like (Nx.get [ 0 ] xs) in
    Rune.scan' (fun carry x -> (Nx.add carry x, Nx.zeros_like x)) ~init xs
  in
  let run () = ignore (Nx.to_array (fst (Rune.jit s f xs))) in
  equal ~msg:"bytes copied" int 0 (moved_bytes run)

(* An iterate whose stop every device holds reads it on the program's device,
   that of its first argument: no trip copies the stop between devices. *)
let stop_home set =
  let s = Nx.place (at set (Device 1)) (value [| 1 |]) in
  let x = Nx.place (at set On) (value ~seed:1 [| 4 |]) in
  let f s x =
    let halve x = Nx.mul_s x 0.5 in
    let small x = Nx.less_s (Nx.max (Nx.abs x)) 0.01 in
    (Nx.neg s, Rune.iterate' ~max:20 ~until:small halve x)
  in
  same_pair (outcome (fun () -> f s x)) (jit_pair ~compiles:true f s x);
  let sig_ = T.(tensor @-> tensor @-> returns (pair tensor tensor)) in
  let run () = ignore (Nx.to_array (snd (Rune.jit sig_ f s x))) in
  equal ~msg:"bytes copied" int 0 (moved_bytes run)

let iterated set c =
  cover "carry cut" (carry_cut c);
  let x = Nx.place (at set c.carry) (value ~seed:c.lseed c.lshape) in
  let f x y =
    let halve x = Nx.mul_s x 0.5 in
    let small x = Nx.less_s (Nx.max (Nx.abs x)) 0.01 in
    let x = Rune.iterate' ~max:20 ~until:small halve x in
    (x, Nx.add x y)
  in
  let key = Format.asprintf "iterate, %a" pp_loop_case { c with lseed = 0 } in
  same_pair
    (outcome (fun () -> f x x))
    (jit_pair_as set key ~compiles:true f x x)

(* The gradient in its input of an expert product's sum, its MXFP4 weight
   cut along [n]: the transposed product contracts each row with its
   expert's matrix over [n], which each device sums over its window and the
   devices' sums close by partials. Eager and compiled lie where the input
   does, each within twice the bound of the sum over [n] of the expert's
   decoded columns. *)
let expert_grad set =
  let e = 3 and n = 6 and k = 64 and p = 5 in
  let codes =
    Nx.create Nx.uint8 [| e; n; k / 2 |]
      (Array.init (e * n * k / 2) (fun i -> i * 37 mod 256))
  in
  let scales =
    Nx.init Nx.uint8 [| e; n; k / 32 |] (fun i ->
        118 + (Array.fold_left ( + ) 0 i mod 19))
  in
  let ids = Nx.create Nx.int64 [| p |] [| 2L; 0L; -1L; 2L; 1L |] in
  let x = value [| p; k |] in
  (* Each position's expert's columns summed over [n], at float64: zeros for
     an id out of range. *)
  let column t =
    let summed = Nx.sum ~axes:[ 1 ] t in
    let named = Nx.maximum ids (Nx.scalar_like ids 0L) in
    let picked = Nx.take ~axis:0 named summed in
    let inside =
      Nx.logical_and (Nx.greater_equal_s ids 0L)
        (Nx.less_s ids (Int64.of_int e))
    in
    Nx.where (Nx.unsqueeze ~axes:[ 1 ] inside) picked (Nx.zeros_like picked)
  in
  let decoded = Nx_quant.dequant Nx.float64 (Nx_quant.mxfp4 ~scales codes) in
  let cut = at set (Split 1) and on = at set On in
  let w = Nx_quant.mxfp4 ~scales:(Nx.place cut scales) (Nx.place cut codes) in
  let g ids x =
    Rune.grad' (fun x -> Nx.sum (Nx_quant.apply_experts ~ids w x)) x
  in
  let ids' = Nx.place on ids and x' = Nx.place on x in
  let eager = g ids' x' in
  let exact = column decoded and mass = column (Nx.abs decoded) in
  let bound = Nx.mul_s mass (2. *. product (n + 1)) in
  within ~bound exact (Nx.cast Nx.float64 (Nx.place Nx.Host.on eager));
  equal ~msg:"placement" (placement ()) on (Nx.placement eager);
  match compiled g ids' x' with
  | Value jit -> within ~bound:(Nx.mul_s bound 2.) eager jit
  | Raised m -> fail m

(* Replicas

   A compiled sum over a cut axis into a result whole on each device holds one
   value on every device, bit for bit: a result shorter than the devices, which
   each computes whole, and one whose share each computes and copies to the
   others. The terms' magnitudes span twenty binades, so that two orders of
   addition round apart. *)

let replicas set cols =
  let rows = 9 in
  let x =
    Nx.create f32 [| rows; cols |]
      (Array.init (rows * cols) (fun i ->
           ldexp (sin (float_of_int (i + 1))) (i * 7 mod 20)))
  in
  let x = Nx.place (at set (Split 0)) x in
  let f x _ = Nx.sum ~axes:[ 0 ] x in
  match compiled f x x with
  | Value y ->
      equal ~msg:"placement" (placement ()) (at set On) (Nx.placement y);
      let shard a = Array.map Int32.bits_of_float (Nx_array.to_array a) in
      let bs =
        Array.map shard (Iarray.to_array (Nx.Repr.shards ~by:"test" y))
      in
      Array.iteri
        (fun k b ->
          equal ~msg:(Printf.sprintf "device %d" k) (array int32) bs.(0) b)
        bs
  | Raised m -> fail m

(* Assemblies

   An assembly of pieces on one device of a split program gives eager's bits
   ({!Nx.Prim.Assemble}: the last piece's element where pieces overlap, the
   fill where none holds the index), whether its pieces tile it, overlap,
   leave a gap or both, run backwards or by steps, are runs of the storage or
   not, of a real, a complex or a sub-byte dtype. *)

let range start count step = { Nx_array.Move.start; count; step }

let whole n = range 0 n 1

(* Each case: its shape, and each piece's region, a range per axis. *)
let assemblies =
  [
    ("pieces that tile it", [| 6 |], [ [ range 3 3 1 ]; [ range 0 3 1 ] ]);
    ( "overlapping pieces that leave a gap",
      [| 6 |],
      [ [ range 0 3 1 ]; [ range 2 3 1 ] ] );
    ("a gap alone", [| 6 |], [ [ range 0 2 1 ]; [ range 3 2 1 ] ]);
    ("one piece over another", [| 6 |], [ [ range 0 6 1 ]; [ range 1 2 1 ] ]);
    ("a piece backwards", [| 6 |], [ [ range 5 3 (-1) ]; [ range 0 3 1 ] ]);
    ("pieces by steps", [| 6 |], [ [ range 0 3 2 ]; [ range 1 2 2 ] ]);
    ("no piece", [| 6 |], []);
    ( "rows that tile it",
      [| 4; 6 |],
      [ [ range 2 2 1; whole 6 ]; [ range 0 2 1; whole 6 ] ] );
    ( "columns that tile it",
      [| 4; 6 |],
      [ [ whole 4; range 3 3 1 ]; [ whole 4; range 0 3 1 ] ] );
    ( "boxes apart along one axis or the other",
      [| 4; 6 |],
      [
        [ range 0 2 1; range 0 3 1 ];
        [ range 0 2 1; range 3 3 1 ];
        [ range 2 2 1; whole 6 ];
      ] );
    ( "boxes that meet on both axes",
      [| 4; 6 |],
      [ [ range 0 3 1; range 0 4 1 ]; [ range 2 2 1; range 3 3 1 ] ] );
  ]

(* The assembly of pieces at [regions] into a value of [shape], [dt] and [fill]
   on the first device of [set], each piece made from a value cut across the
   set. *)
let assembly (type v s d) (set : d set) (dt : (v, s) Nx.dtype) of_real
    (fill : v) shape regions x =
  let p = Nx.place (at set (Device 0)) x in
  let piece i rs =
    let counts =
      Array.of_list (List.map (fun (r : Nx_array.Move.range) -> r.count) rs)
    in
    let n = Array.fold_left ( * ) 1 counts in
    let y = Nx.reshape counts (Nx.slice [ R (i, i + n) ] p) in
    (Iarray.of_list rs, of_real (Nx.mul_s y (float_of_int (i + 2))))
  in
  Nx.Prim.eval ~by:"assembly"
    (Assemble
       {
         dtype = dt;
         shape = Iarray.of_array shape;
         fill;
         pieces = List.mapi piece regions;
       })

(* Each assembly at float32, complex64 and int4, over two devices: the call of
   the program that assembles it from a value cut across them, and the codes
   eager computation gives. *)
type assembled_dtype = Real | Complex | Sub_byte

let dtype_name = function
  | Real -> "float32"
  | Complex -> "complex64"
  | Sub_byte -> "int4"

let assembly_call (shape, regions, dt) =
  let set = two in
  let x = Nx.place (at set (Split 0)) (value [| 24 |]) in
  let call f =
    (Batch.call T.tensor x T.tensor f codes, outcome (fun () -> codes (f x)))
  in
  match dt with
  | Real -> call (assembly set f32 Fun.id (-0.) shape regions)
  | Complex ->
      let c64 y = Nx.complex Nx.complex64 ~re:y ~im:(Nx.neg y) in
      call
        (assembly set Nx.complex64 c64
           { Complex.re = 7.; im = -0. }
           shape regions)
  | Sub_byte ->
      let int4 y = Nx.cast Nx.int4 (Nx.mul_s y 3.) in
      call (assembly set Nx.int4 int4 (-5) shape regions)

let assembly_rows =
  List.concat_map
    (fun (name, shape, regions) ->
      List.map
        (fun dt -> (name ^ ", " ^ dtype_name dt, (shape, regions, dt)))
        [ Real; Complex; Sub_byte ])
    assemblies

(* The rows' eager codes, made with their calls, by row. *)
let assembly_eager = Hashtbl.create 40

(* The rows compile twelve to a program ({!Batch}). *)
let assembly_results =
  Batch.table ~per:12
    (fun (id, row) ->
      let call, eager = assembly_call row in
      Hashtbl.replace assembly_eager id eager;
      call)
    assembly_rows

let assembled ((id, _) as row) =
  Compiled.here ();
  let compiled = List.assq row assembly_results in
  let jit = outcome compiled in
  equal (outcome_t codes_t) (Hashtbl.find assembly_eager id) jit

(* The bytes [run] copies between devices. *)
let copied run =
  let _, events = Rig.Profile.take run in
  List.fold_left
    (fun n -> function
      | Rig.Profile.Copy { src; dst; bytes; _ } when not (Rig.equal src dst) ->
          n + bytes
      | _ -> n)
    0 events

(* A device's window of a value gathered whole on it reads the pieces within
   the window. The gradient of [sum (x · place on (w ⊙ w))], [w] of 4 rows cut
   across [n] devices and [x] of 8 rows by 4 cut along its rows, is
   [2 w ⊙ xᵀ 1]: each device sums its rows of [x] into a partial [xᵀ 1] of 4
   rows by 3, the closing gathers its sums whole on every device, and the
   cotangent placed back at [w] keeps each device's window. Each device then
   reads its rows of every device's partial, copied to it, [n - 1] windows of
   [4 / n] rows by 3 float32s from each device, [48 (n - 1)] bytes in all, and
   its own sums: the others' sums are copied nowhere. *)
let own_window set =
  let n = List.length (Nx.Devices.to_list set.s) in
  let x = Nx.place (at set (Split 0)) (value [| 8; 4 |]) in
  let w = Nx.place (at set (Split 0)) (value ~seed:1 [| 4; 3 |]) in
  let loss w = Nx.sum (Nx.matmul x (Nx.place (at set On) (Nx.mul w w))) in
  let g w _ = Rune.grad' loss w in
  let eager = g w w in
  let step = Rune.jit T.(tensor @-> tensor @-> returns tensor) g in
  (match compiled g w w with
  | Value jit ->
      equal ~msg:"placement" (placement ()) (Nx.placement eager)
        (Nx.placement jit);
      let host x = Nx.abs (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) in
      let sums = Nx.reshape [| 4; 1 |] (Nx.sum ~axes:[ 0 ] (host x)) in
      let mass = Nx.mul (Nx.mul_s (host w) 2.) sums in
      within ~bound:(Nx.mul_s mass (2. *. gamma 9)) eager jit
  | Raised m -> fail m);
  equal ~msg:"bytes copied" int
    (48 * (n - 1))
    (copied (fun () -> ignore (Nx.to_array (step w w))))

(* Two assemblies of the same computed pieces, crossed, as [[a; b]] and
   [[b; a]], on each device of a cut argument, give eager's bits, each piece
   correctly rounded. *)
let crossed set =
  let x = Nx.place (at set (Split 0)) (value [| 8 |]) in
  let f x _ =
    let a = Nx.mul_s x 0.25 and b = Nx.add_s x 1. in
    Nx.sub (Nx.stack ~axis:1 [ a; b ]) (Nx.stack ~axis:1 [ b; a ])
  in
  let eager = outcome (fun () -> f x x) in
  equal (outcome_t codes_t) (omap codes eager) (omap codes (compiled f x x))

(* An assembly that holds one value at two regions, a remat's gradient or a
   scan's rows, gives eager's bits over two devices: the argument cut along its
   columns, whole on each device, or whole on one. *)
type repeat = Gradient_twice | Rows_twice | Rows_twice_then_x

let repeats =
  [
    ( "[g; g], g a remat's gradient, cut along columns",
      (Split 1, Gradient_twice) );
    ("[s; s], s a scan's rows, whole on each device", (On, Rows_twice));
    ( "[[s; s]; x], s a scan's rows, on one device of two",
      (Device 0, Rows_twice_then_x) );
  ]

let repeated (_, (cut, form)) =
  Compiled.here ();
  let x = Nx.place (at two cut) (value [| 4; 4 |]) in
  let rows x =
    snd
      (Rune.scan T.unit T.tensor T.tensor
         (fun () r -> ((), Nx.add r r))
         ~init:() x)
  in
  let squared =
    Rune.remat T.(tensor @-> returns tensor) (fun x -> Nx.mul x x)
  in
  let gradient x = Rune.grad' (fun x -> Nx.sum (squared x)) x in
  let twice v = Nx.concatenate ~axis:0 [ v; v ] in
  let f x _ =
    match form with
    | Gradient_twice -> twice (gradient x)
    | Rows_twice -> twice (rows x)
    | Rows_twice_then_x -> Nx.concatenate ~axis:0 [ twice (rows x); x ]
  in
  (* Compiled first: a region left unwritten could hold the bits an eager call
     left in freed storage. *)
  let jit = omap bits (compiled f x x) in
  equal (outcome_t bits_t) (omap bits (outcome (fun () -> f x x))) jit

(* Each device's window of an assembly is an assembly on that device, selected
   or stored by the rule of one device: a cut argument padded along its uncut
   axis is one view over the fill on each device, selected in its reader's
   kernel, so each device holds its window of the result alone, 4 rows of 32
   float32 elements. *)
let cut_selection () =
  Compiled.here ();
  let x = Nx.place (Two.split ~axis:0) (value [| 8; 16 |]) in
  let f x = Nx.add_s (Nx.pad [| (0, 0); (0, 16) |] 0. x) 1. in
  let bytes = Rune.footprint T.(tensor @-> returns tensor) f x in
  equal
    (list (pair string int))
    [ ("m0", 4 * 32 * 4); ("m1", 4 * 32 * 4) ]
    (List.filter_map
       (fun (r, b) ->
         if Rig.equal r Rig.host then None else Some (Rig.name r, b))
       bytes)

(* An assembly of constant pieces over its background, the gradient of two reads
   of disjoint strided rows of a value cut along its columns, is selected in its
   reader's kernel on each device: each device holds its window of the gradient
   and of its reciprocal, 64 rows of 32 float32 elements each. *)
let cut_constant_pieces () =
  Compiled.here ();
  let x = Nx.place (Two.split ~axis:1) (value [| 64; 64 |]) in
  let f x =
    let g =
      Rune.grad'
        (fun w ->
          let z = Nx.mul_s w 0. in
          Nx.sum
            (Nx.concatenate ~axis:0
               [
                 Nx.neg (Nx.slice [ Rs (0, 64, 2) ] z);
                 Nx.neg (Nx.slice [ Rs (1, 64, 4) ] z);
               ]))
        x
    in
    (g, Nx.recip g)
  in
  let bytes = Rune.footprint T.(tensor @-> returns (pair tensor tensor)) f x in
  equal
    (list (pair string int))
    [ ("m0", 2 * 64 * 32 * 4); ("m1", 2 * 64 * 32 * 4) ]
    (List.filter_map
       (fun (r, b) ->
         if Rig.equal r Rig.host then None else Some (Rig.name r, b))
       bytes)

(* A value the program stores for a loop and returns, the masked product a
   dropout computes, which three operations read, padded over its background and
   read by a scan as rows, is computed into its result, where the scan reads it
   (rune.mli, Compiled programs): on the host and on two devices, the value
   whole on each or cut along its columns, each device takes no more than with
   an argument scanned in its place, and the call gives eager's bits. *)
let stored_for_a_loop () =
  Compiled.here ();
  let x0 = value [| 64; 64 |] and z0 = value ~seed:1 [| 68; 64 |] in
  let summed init a =
    fst
      (Rune.scan T.tensor T.tensor T.unit (fun c r -> (Nx.add c r, ())) ~init a)
  in
  let f ~own (k, (x, z)) =
    let mask = Nx.cast f32 (Nx.Rng.bernoulli ~key:k (Nx.full_like x 0.9)) in
    let m = Nx.mul x mask in
    let y = Nx.add (Nx.mul x m) m in
    let a = Nx.pad [| (2, 2); (0, 0) |] 0. m in
    (a, summed (Nx.get [ 0 ] y) (if own then a else z))
  in
  let check name whole at =
    let s =
      T.(
        pair Nx.Rng.ptree (pair tensor tensor) @-> returns (pair tensor tensor))
    in
    let args =
      (Nx.Rng.place whole (Nx.Rng.key 5), (Nx.place at x0, Nx.place at z0))
    in
    let ea, ec = f ~own:true args and ja, jc = Rune.jit s (f ~own:true) args in
    equal ~msg:(name ^ ": the result") bits_t (bits ea) (bits ja);
    equal ~msg:(name ^ ": the scan") bits_t (bits ec) (bits jc);
    let fp own = Rune.footprint s (f ~own) args in
    List.iter2
      (fun (r, scanned) (_, argument) ->
        at_most ~msg:(name ^ " on " ^ Rig.name r) int ~than:argument scanned)
      (fp true) (fp false)
  in
  check "on the host" Nx.Host.on Nx.Host.on;
  check "whole on two devices" Two.on Two.on;
  check "cut along its columns" Two.on (Two.split ~axis:1)

(* Gathers

   A program that places an argument so that a device holds more of it, a cut
   argument placed whole on each device or, on the mesh, whole along one of
   its axes, compiles, as one that gathers a value it computes or whose
   gradient places a cut cotangent at a whole weight does. Each gives eager's
   bits. *)

let gather_kinds set =
  let x = Nx.place (at set (Split 0)) (value [| 8; 3 |]) in
  let w = Nx.place (at set On) (value ~seed:1 [| 8; 3 |]) in
  let whole x _ = Nx.place (at set On) x in
  let same got f =
    equal (outcome_t bits_t)
      (omap bits (outcome (fun () -> f x w)))
      (omap bits got)
  in
  same (compiled whole x w) whole;
  let computed x _ = Nx.place (at set On) (Nx.mul x x) in
  same (compiled computed x w) computed;
  let grad x w =
    Rune.grad' (fun w -> Nx.sum (Nx.mul (Nx.place (at set (Split 0)) w) x)) w
  in
  same (compiled grad x w) grad;
  match set.mesh with
  | None -> ()
  | Some mesh ->
      let x = Nx.place (at set (Mesh (0, 1))) (value [| 8; 4 |]) in
      let rows x _ = Nx.place (Nx.Placement.mesh mesh [ (0, [ "x" ]) ]) x in
      let got = compiled rows x x in
      equal (outcome_t bits_t)
        (omap bits (outcome (fun () -> rows x x)))
        (omap bits got)

(* Written positions

   Positions written in the program ([Nx.L]) and the probabilities of
   {!Nx.quantile} are constants of the call: a compiled slice, update or
   quantile at them gives eager's placement and bits, on the host and over
   two devices, the value whole on each or cut along either axis. *)

type written_case = {
  rows : int;
  ps : int list;
  qs : float array;
  cut : cut;
  wseed : int;
}

let pp_written ppf c =
  Format.fprintf ppf "%d rows, %a, positions %a, probabilities %a, seed %d"
    c.rows pp_cut c.cut Operand.pp_shape (Array.of_list c.ps)
    (Format.pp_print_list ~pp_sep:Format.pp_print_space Format.pp_print_float)
    (Array.to_list c.qs) c.wseed

(* Positions and probabilities, constants of the call, so that each compiles a
   program of its own at each cut: none, one and several of each, a negative
   position and a repeated one, at the ends and between them. *)
let written_forms ~cuts =
  let w rows ps qs = (rows, ps, qs) in
  List.concat_map
    (fun (rows, ps, qs) ->
      List.map (fun cut -> { rows; ps; qs; cut; wseed = 0 }) cuts)
    [
      w 3 [] [| 0.5 |];
      w 1 [ 0 ] [||];
      w 5 [ -1; 2; 2 ] [| 0.; 0.3; 1. |];
      w 4 [ 3; -4; 0; 1 ] [| 0.75; 0.5 |];
      w 2 [ -2 ] [| 1. |];
    ]

let written_cases forms =
  drawn ~pp:pp_written (fun c wseed -> { c with wseed }) forms

let written set c =
  Compiled.here ();
  let count l = List.length l in
  cover "no position" (c.ps = []);
  cover "one position" (count c.ps = 1);
  cover "several positions" (count c.ps > 1);
  cover "a negative position" (List.exists (fun p -> p < 0) c.ps);
  cover "a repeated position"
    (count (List.sort_uniq compare c.ps) < count c.ps);
  cover "no probability" (c.qs = [||]);
  cover "one probability" (Array.length c.qs = 1);
  cover "several probabilities" (Array.length c.qs > 1);
  let x = Nx.place (at set c.cut) (value ~seed:c.wseed [| c.rows; 3 |]) in
  let same (name, eager, jit) =
    cover (name ^ " computes") (match eager with Value _ -> true | _ -> false);
    match (eager, jit) with
    | Value e, Value j ->
        equal ~msg:(name ^ ": placement") (placement ()) (Nx.placement e)
          (Nx.placement j);
        equal ~msg:name bits_t (bits e) (bits j)
    | _ ->
        equal ~msg:name (outcome_t bits_t) (omap bits eager) (omap bits jit)
  in
  let named =
    [
      ("slice", fun x -> Nx.slice Nx.[ L c.ps ] x);
      ("set", fun x -> Nx.set Nx.[ L c.ps ] (Nx.scalar_like x 9.) x);
      ("quantile", fun x -> Nx.quantile ~axis:0 c.qs x);
    ]
  in
  let key = Format.asprintf "%a" pp_written { c with wseed = 0 } in
  List.iter same (each_compiled set key named x)

(* Small integers, so that every sum is exact in any order. *)
let integers ?(seed = 0) shape =
  let n = Array.fold_left ( * ) 1 shape in
  Nx.create f32 shape
    (Array.init n (fun i -> float_of_int ((((seed * 7) + (i * 5)) mod 9) - 4)))

(* Other sets

   A program that places a value onto another set compiles, an argument or a
   value it computes: it computes on the devices of every set it reaches, and
   gives eager's placements and bits. Between calls the other set's devices
   hold nothing of it, since a split program takes its storage per run. *)

let others =
  Array.init 2 (fun k ->
      Result.get_ok (Rig.software (Printf.sprintf "other-%d" k)))

module Other = (val Nx.devices (Array.to_list others))

(* A set no kernel library computes on: a software device and a device that does
   not run on the host. *)
module Bare = (val Nx.devices [ m 3; Nx_array_support.off_host () ])

(* An offload: weights on one device placed whole on each device of the other
   set; and a value cut across it. *)
let elsewhere_forms =
  [
    form 2 [| 4; 3 |] (Device 0) On;
    form 4 [| 3; 2 |] (Device 2) On;
    form 2 [| 4; 3 |] (Split 0) (Split 1);
    form 3 [| 6 |] (Split 0) (Split 0);
  ]

let elsewhere_cases =
  drawn ~pp:pp_case (fun c seed -> { c with seed }) elsewhere_forms

(* Eager's bits and placement of [f x y], from [got], its compiled call. *)
let same_outcome f x y got =
  let eager = outcome (fun () -> f x y) in
  equal (outcome_t bits_t) (omap bits eager) (omap bits got);
  equal
    (outcome_t (placement ()))
    (omap Nx.placement eager) (omap Nx.placement got)

let same_compiled f x y = same_outcome f x y (compiled f x y)

(* [same_compiled] of the function [set] keeps under [key]. *)
let same_compiled_as set key f x y =
  same_outcome f x y (compiled_as set key f x y)

(* A product of rows by two matrices cut along them, fewer than the devices,
   its ids in range and out of it, kept as the devices' terms, with [init] and
   without: compiled, it lies as eagerly, and closes to the host's bits. A
   device of no matrix has a term too. *)
let few_matrices set =
  let ids = Nx.create Nx.int64 [| 4 |] [| 1L; 0L; 2L; 1L |] in
  let x = integers ~seed:1 [| 4; 3 |] and w = integers ~seed:2 [| 2; 3; 2 |] in
  let init = integers ~seed:3 [| 4; 2 |] in
  let on v = Nx.place (at set On) v in
  let terms ids (x, w, init) =
    let product ?init () = Nx.matmul_segments ~sum:true ?init ids x w in
    (product (), product ~init ())
  in
  let args = (on x, Nx.place (at set (Split 0)) w, on init) in
  let before = Rune.evaluations () in
  let bare, joined =
    Rune.jit
      T.(
        tensor
        @-> triple tensor tensor tensor
        @-> returns (pair tensor tensor))
      terms (on ids) args
  in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  let bare', joined' = terms (on ids) args in
  let same msg host eager jit =
    equal ~msg (placement ()) (Nx.placement eager) (Nx.placement jit);
    equal ~msg bits_t (bits host) (bits (Nx.place Nx.Host.on jit))
  in
  same "without init" (Nx.matmul_segments ids x w) bare' bare;
  same "with init" (Nx.matmul_segments ~init ids x w) joined' joined

(* A reduction along each axis and a running sum along each of a ramp of the
   coordinates of [x]'s shape, of no loads at [x]'s placement, beside [x]:
   compiled, each window reads its coordinates from its start. *)
let unloaded (type d) (set : d set) cut =
  let module E = Nx_kernel.Prog.E in
  let x = Nx.place (at set cut) (value [| 5; 3 |]) in
  let c a = E.cast f32 (E.coord a) in
  let ramp = E.(add (mul (c 0) (const f32 3.)) (c 1)) in
  let prog = Nx_kernel.Prog.of_exprs ~ins:[||] [| E.any ramp |] in
  let layout = Nx_array.Layout.contiguous [| 5; 3 |] in
  let f x _ =
    let p = Nx.placement x in
    let reduced a =
      fst
        (Nx.Prim.eval ~by:"test"
           (Reduce
              {
                layout;
                axes = [| a |];
                prog;
                reductions = [ Monoid (Sum, 0, f32) ];
                loads = [||];
                at = Some p;
              }))
    and running a =
      Nx.Prim.eval ~by:"test"
        (Scan
           {
             layout;
             axis = a;
             prog;
             reduction = Monoid (Sum, 0, f32);
             loads = [||];
             carry = None;
             at = Some p;
           })
    in
    let y = Nx.add (running 0) (running 1) in
    Nx.add (Nx.add y (Nx.reshape [| 1; 3 |] (reduced 0)))
      (Nx.add x (Nx.reshape [| 5; 1 |] (reduced 1)))
  in
  same_compiled f x x

let elsewhere set c =
  cover "cut across the other set"
    (match c.y with Split _ -> true | _ -> false);
  cover "an offload"
    (match (c.x, c.y) with Device _, (On | Mesh _) -> true | _ -> false);
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let there =
    match c.y with
    | On | Mesh _ -> Other.on
    | Split a -> Other.split ~axis:a
    | Device k -> Nx.Placement.device Other.v others.(k mod 2)
  in
  let back = at set (match c.y with Device _ -> On | y -> y) in
  let computed x y =
    let z = Nx.place there (Nx.mul x y) in
    Nx.place back (Nx.sub (Nx.mul_s z 2.) z)
  in
  let argument x _ = Nx.place back (Nx.place there x) in
  same_compiled_as set (form_key "computed there" c) computed x x;
  same_compiled_as set (form_key "placed there" c) argument x x

(* A partial sum placed onto another set closes there: [(n, k, seed)], a width
   [k] cut across [n] devices, evenly, unevenly, or fewer than the devices. *)
let closing_forms = [ (2, 3, 0); (4, 2, 0); (2, 4, 0); (3, 0, 0) ]

let closing_cases =
  drawn
    ~pp:(fun ppf (n, k, seed) ->
      Format.fprintf ppf "%d devices, width %d, seed %d" n k seed)
    (fun (n, k, _) seed -> (n, k, seed))
    closing_forms

let closing set n k seed =
  cover "windows of unequal extents" (k mod n <> 0);
  cover "an empty window" (k < n);
  let x = Nx.place (at set (Split 1)) (integers ~seed [| 3; k |]) in
  let w = Nx.place (at set (Split 0)) (integers ~seed:(seed + 1) [| k; 2 |]) in
  let f x w =
    Nx.place (at set On) (Nx.place Other.on (Nx.matmul ~sum:true x w))
  in
  same_compiled_as set (Printf.sprintf "closing %d %d" n k) f x w

(* A detour through a set without kernels: eagerly the operation raises, under
   jit it compiles and gives the arithmetic computed on the host. *)
let bare_detour () =
  Compiled.here ();
  let there = Nx.Placement.device Bare.v (m 3) in
  let xs = value [| 4; 3 |] in
  let x = Nx.place Two.on xs in
  let f x y =
    let z = Nx.place there (Nx.mul x y) in
    Nx.place Two.on (Nx.sub (Nx.add z z) z)
  in
  raises_match (Exn.invalid_arg ~sub:"has no kernels") (fun () -> f x x);
  let expected = bits (Nx.mul xs xs) in
  match compiled f x x with
  | Value y -> equal ~msg:"the host's arithmetic" bits_t expected (bits y)
  | Raised why -> fail ("compiled raised: " ^ why)

(* The other set shares a device with the program's: of a value cut across
   it, the piece already on that device moves nowhere, so only the other
   device's piece is copied there and back. *)
module Both = (val Nx.devices [ m 1; others.(0) ])

let shared_device () =
  Compiled.here ();
  let on_one = Nx.Placement.device Two.v (m 1) in
  let rows = 4 and columns = 3 in
  let x = Nx.place on_one (value [| rows; columns |]) in
  let f x y =
    let z = Nx.place (Both.split ~axis:0) (Nx.mul x y) in
    Nx.place on_one (Nx.add z z)
  in
  same_compiled f x x;
  let step = Rune.jit T.(tensor @-> tensor @-> returns tensor) f in
  ignore (Nx.to_array (step x x));
  let _, events =
    Rig.Profile.take (fun () -> ignore (Nx.to_array (step x x)))
  in
  let between a b =
    List.fold_left
      (fun n -> function
        | Rig.Profile.Copy { src; dst; bytes; _ }
          when Rig.equal src a && Rig.equal dst b ->
            n + bytes
        | _ -> n)
      0 events
  in
  let piece = rows / 2 * columns * 4 in
  equal ~msg:"bytes to the other device" int piece (between (m 1) others.(0));
  equal ~msg:"bytes back" int piece (between others.(0) (m 1))

(* A detour inside a scan's step. *)
let scan_detour set =
  let here = at set (Device 0) in
  let x = Nx.place here (value [| 3; 2 |]) in
  let xs = Nx.place here (value ~seed:1 [| row_count; 3; 2 |]) in
  let step carry row =
    let z = Nx.place Other.on (Nx.mul carry row) in
    (Nx.place here (Nx.sub (Nx.mul_s z 2.) z), Nx.neg row)
  in
  let f x xs = Rune.scan' step ~init:x xs in
  same_pair (Value (f x xs)) (jit_pair ~compiles:true f x xs)

(* What a detour leaves on the devices of the set it visits, the argument's
   and the computed value's, once a call returns, the first included, while its
   program lives: nothing. A device's bytes are counted over devices of their
   own. *)
let held_rigs =
  List.init 2 (fun k ->
      Result.get_ok (Rig.software (Printf.sprintf "place-held-%d" k)))

module Held = (val Nx.devices held_rigs)

let settled_on rigs =
  for _ = 1 to 4 do
    Gc.full_major ();
    List.iter Rig.free_cache rigs
  done;
  List.map Rig.allocated rigs

let held set =
  let n = 65536 in
  let there = Held.on in
  let back = at set On in
  let x = Nx.place back (value [| n |]) in
  let computed x y =
    let z = Nx.place there (Nx.mul x y) in
    Nx.place back (Nx.sub (Nx.add z z) z)
  in
  let argument x _ = Nx.place back (Nx.place there x) in
  let stays name f =
    let g = Rune.jit T.(tensor @-> tensor @-> returns tensor) f in
    let run () = ignore (Nx.to_array (g x x)) in
    let none = settled_on held_rigs in
    let calls = Rune.evaluations () in
    let holds what =
      equal
        ~msg:(name ^ ": bytes on the other set " ^ what)
        (list int) none (settled_on held_rigs)
    in
    run ();
    holds "after the first call";
    run ();
    holds "after the second";
    Compiled.here ();
    equal ~msg:(name ^ ": no call evaluated") int 0
      (Rune.evaluations () - calls);
    (* A last call keeps the program reachable through every count. *)
    run ()
  in
  stays "computed" computed;
  stays "an argument" argument

(* Kernels

   Each device that holds elements of an operation's results runs a kernel of
   its own for its window, and a device whose window is empty runs none, nor
   does the host. A profile names a submission's kernels, joined by commas, on
   the device that ran them. The first windows of a cut hold its elements. *)

let kernels set n rows =
  let x = Nx.place (at set (Split 0)) (value [| rows; 3 |]) in
  let f x _ = Nx.exp x in
  let step = Rune.jit T.(tensor @-> tensor @-> returns tensor) f in
  ignore (Nx.to_array (step x x));
  let _, events =
    Rig.Profile.take (fun () -> ignore (Nx.to_array (step x x)))
  in
  let ran =
    List.concat_map
      (function
        | Rig.Profile.Work { device; name; _ }
          when not (List.mem name [ "copies"; "fills"; "words" ]) ->
            List.map (fun _ -> Rig.name device) (String.split_on_char ',' name)
        | _ -> [])
      events
  in
  let holding =
    List.filteri (fun k _ -> k < min n rows) (Nx.Devices.to_list set.s)
  in
  Compiled.here ();
  equal ~msg:"the devices of the kernels" (list string)
    (List.sort compare (List.map Rig.name holding))
    (List.sort compare ran)

(* Searches

   A function searched at a width compiles over software devices, its candidates
   timed on a device of the set: no call is evaluated, and it gives eager's
   bits. The search ignores its cache, so that it times candidates. *)

let searched set c =
  let x = Nx.place (at set c) (value [| 8; 3 |]) in
  let f x = Nx.add_s (Nx.mul x x) 0.5 in
  let before = Rune.evaluations () in
  let y =
    Tolk.Setting.context
      [ B (Tolk.Setting.ignore_beam_cache, true) ]
      (fun () -> Rune.jit' ~beam:1 f x)
  in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal bits_t (bits (f x)) (bits y)

(* Moves

   Positions that a placement leaves whole along an axis they repeat, as a
   broadcast does, move one element along it, as eager moves them: a take along
   axis 1 of a batch cut along axis 0, by a row of positions cut along axis 1
   and broadcast along axis 0, copies between the devices the row's windows
   alone. *)

let moves set =
  let x = Nx.place (at set (Split 0)) (value [| 4; 3 |]) in
  let row = Nx.create Nx.int64 [| 1; 3 |] [| 2L; 0L; 1L |] in
  let row = Nx.place (at set (Split 1)) row in
  let f x row = Nx.take_along_axis ~axis:1 (Nx.broadcast_to [| 4; 3 |] row) x in
  let step = Rune.jit T.(tensor @-> tensor @-> returns tensor) f in
  equal bits_t (bits (f x row)) (bits (step x row));
  let _, events =
    Rig.Profile.take (fun () -> ignore (Nx.to_array (step x row)))
  in
  let copied =
    List.fold_left
      (fun n -> function
        | Rig.Profile.Copy { src; dst; bytes; _ } when not (Rig.equal src dst)
          ->
            n + bytes
        | _ -> n)
      0 events
  in
  Compiled.here ();
  equal ~msg:"bytes copied" int (3 * 8) copied

(* A value whole on each device placed onto a mesh moves a window along each
   axis from one start, axes of other extents. *)
let onto_mesh set =
  match set.mesh with
  | None -> ()
  | Some mesh ->
      let x = Nx.place (at set On) (value [| 4; 2 |]) in
      let at = Nx.Placement.mesh mesh [ (0, [ "x" ]); (1, [ "y" ]) ] in
      let f x _ = Nx.place at (Nx.mul x x) in
      let eager = outcome (fun () -> f x x) in
      equal (outcome_t bits_t) (omap bits eager) (omap bits (compiled f x x))

(* Constants of the host that a step places whole on each device, as vega's
   schedules place their numbers beside the step's counter, are copied to each
   device once per program (rune.mli's Compiled programs): the first call
   copies six float32s to each device, a later call none, and each call gives
   eager's bits. *)
let placed_constants set =
  let devices = Nx.Devices.to_list set.s in
  let cs = List.init 6 (fun k -> Nx.scalar f32 (float_of_int (k + 1) /. 7.)) in
  let f step =
    let pl = Nx.place (Nx.placement step) in
    List.fold_left
      (fun acc c -> Nx.add (Nx.mul acc (pl c)) (pl c))
      (Nx.cast f32 step) cs
  in
  let g = Rune.jit T.(tensor @-> returns tensor) f in
  let onto run =
    let y, events = Rig.Profile.take run in
    let count n = function
      | Rig.Profile.Copy { src; dst; bytes; _ }
        when (not (Rig.equal src dst)) && List.exists (Rig.equal dst) devices
        ->
          n + bytes
      | _ -> n
    in
    (y, List.fold_left count 0 events)
  in
  let before = Rune.evaluations () in
  List.iteri
    (fun i expected ->
      let step = Nx.place (at set On) (Nx.scalar Nx.int32 (Int32.of_int i)) in
      let y, bytes = onto (fun () -> g step) in
      Compiled.here ();
      equal ~msg:(Printf.sprintf "bytes copied, call %d" i) int expected bytes;
      equal ~msg:"bits" bits_t (bits (f step)) (bits y))
    [ 6 * 4 * List.length devices; 0; 0; 0 ];
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before)

(* Keys

   A key's placement inside a program is its argument's, and a draw at it,
   plus a constant at its uncut placement, gives eager's placement and, a
   compiled draw being eager's (rune.mli's Numerics), its bits, from a drawn
   key: a key whole on each device, one on device 1, and a batch of [4] cut
   along axis 0. *)
let key_placement seed set =
  let draw k =
    let at = Nx.Rng.placement k in
    Nx.add
      (Nx.Rng.normal_at at ~key:k f32 [| 3 |])
      (Nx.full_at Nx.Placement.(closed (uncut at)) f32 [| 3 |] 0.5)
  in
  let root = Nx.Rng.key seed in
  List.iter
    (fun (name, c, key) ->
      let k = Nx.Rng.place (at set c) key in
      (* One program a placement, its key's placement read where it traces. *)
      let inside, g =
        kept set.keys name (fun () ->
            let inside = ref None in
            let g =
              Rune.jit
                T.(Nx.Rng.ptree @-> returns tensor)
                (fun k ->
                  inside := Some (Nx.Rng.placement k);
                  draw k)
            in
            (inside, g))
      in
      let jit = g k in
      let eager = draw k in
      equal ~msg:(name ^ ": inside the program")
        (option (placement ()))
        (Some (Nx.Rng.placement k))
        !inside;
      equal ~msg:(name ^ ": placement") (placement ()) (Nx.placement eager)
        (Nx.placement jit);
      equal ~msg:name bits_t (bits eager) (bits jit))
    [
      ("a key on each device", On, root);
      ("a key on device 1", Device 1, root);
      ("a batch cut along axis 0", Split 0, Nx.Rng.split_batch ~n:4 root);
    ]

(* Programs

   A program for one device serves every device of its target, so the
   programs a data-parallel step over [n] software devices takes do not grow
   with [n]: each device's kernels, its stores of pieces into their runs of an
   assembly included, are another's. The count is the same over 4, 8 and 16
   devices, and over 2 at most that: a closing whose sum another device
   copies sums its slots in a kernel of its own from 4 devices on, where over
   2 tolk inlines a sum of two slots into each reader (a value reading at
   most 3 buffers is inlined). A step's programs are counted by their keys,
   made or kept, so that one this process made before counts. Over 2, 4, 8
   and 16 devices the hidden width grows with [n], and over 2 to 8, 3, 5 and 6
   among them, every width is 120, so that every cut, the gradients' closing
   sums' included, is even, and each device's windows have one shape. *)

let sixteen =
  Array.init 16 (fun k ->
      Result.get_ok (Rig.software (Printf.sprintf "programs-%d" k)))

(* The number of program keys among the kernels [f ()] compiles, and the
   name and a digest of each key, for a failure to name them. *)
let keys f =
  let (), ks = Tolk.Realize.kernels f in
  let ks = List.map (fun (k : Tolk.Realize.kernel) -> (k.name, k.key)) ks in
  let keys = List.sort_uniq String.compare (List.map snd ks) in
  let named k =
    let name, _ = List.find (fun (_, k') -> String.equal k k') ks in
    name ^ " " ^ String.sub (Digest.to_hex (Digest.string k)) 0 8
  in
  (List.length keys, String.concat ", " (List.map named keys))

(* Counts over the device counts [ns], among them 4, that do not grow with the
   devices: those over 4 devices or more are equal, and those over fewer are
   at most theirs. Each count's kernels name what differs. *)
let flat ?(ns = [ 2; 4; 8; 16 ]) what counts =
  let msg =
    String.concat "\n"
      (List.map2
         (fun n (c, names) ->
           Printf.sprintf "%s over %d: %d: %s" what n c names)
         ns counts)
  in
  let at = List.combine ns (List.map fst counts) in
  let four = List.assoc 4 at in
  List.iter
    (fun (n, c) ->
      if n < 4 then at_most ~msg int ~than:four c else equal ~msg int four c)
    at

(* [inner] is the step's input width and [hidden] its hidden one, by default
   [32] and [16 + n]. *)
let programs ?(inner = 32) ?hidden n =
  let module S = (val Nx.devices (Array.to_list (Array.sub sixteen 0 n))) in
  let hidden = Option.value hidden ~default:(16 + n) in
  let x =
    Nx.place (Nx.Placement.split ~axis:0 S.v) (value [| 4 * n; inner |])
  in
  let on = Nx.Placement.on S.v in
  let w1 = Nx.place on (value ~seed:1 [| inner; hidden |]) in
  let w2 = Nx.place on (value ~seed:2 [| hidden; 4 |]) in
  let step x (w1, w2) =
    let loss (w1, w2) =
      let y = Nx.matmul (Nx.tanh (Nx.matmul x w1)) w2 in
      Nx.mean (Nx.mul y y)
    in
    let g1, g2 = Rune.grad T.(pair tensor tensor) loss (w1, w2) in
    (Nx.sub w1 (Nx.mul_s g1 0.1), Nx.sub w2 (Nx.mul_s g2 0.1))
  in
  let f =
    Rune.jit
      T.(tensor @-> pair tensor tensor @-> returns (pair tensor tensor))
      step
  in
  let evaluated = Rune.evaluations () in
  let programs = keys (fun () -> ignore (f x (w1, w2))) in
  Compiled.here ();
  equal ~msg:"calls evaluated" int evaluated (Rune.evaluations ());
  programs

(* Devices of host memory read their pieces of a host value where they lie, at
   whatever byte each starts. A value of [rows; 2 width] cut over two such
   devices has pieces of one layout whose bytes start [width] elements apart,
   off each other's phase where those bytes are no multiple of 16: the devices
   still run one program, and the call gives eager's elements. Pieces of a dtype
   packed below a byte that start inside one byte lie at two offsets in it, two
   layouts, and pieces of no element run one program at most. *)
let phased (Nx.Dtype.Any dt) rows width =
  let x = Nx.place (Two.split ~axis:1) (Nx.ones dt [| rows; 2 * width |]) in
  let f = Rune.jit' (fun x -> Nx.add x x) in
  let y = ref None in
  let count, names = keys (fun () -> y := Some (f x)) in
  let wide v = bits (Nx.cast Nx.float64 (Nx.place Nx.Host.on v)) in
  equal ~msg:"elements" bits_t (wide (Nx.add x x)) (wide (Option.get !y));
  let msg =
    Printf.sprintf "%s [%d; %d]: %s" (Nx.Dtype.name dt) rows (2 * width) names
  in
  let bits = Nx.Dtype.bits dt in
  if rows = 0 then at_most ~msg int ~than:1 count
  else if bits >= 8 || width * bits mod 8 = 0 then equal ~msg int 1 count

let phases =
  let wide =
    Nx.[ Dtype.Any float16; Any bfloat16; Any float32; Any float64; Any int8 ]
  in
  let packed = Nx.[ Dtype.Any int4; Any uint4 ] in
  List.concat_map (fun dt -> [ (dt, 3, 1); (dt, 3, 4) ]) wide
  @ List.concat_map (fun dt -> [ (dt, 3, 1); (dt, 3, 2) ]) packed
  @ [ (Nx.Dtype.Any Nx.float16, 0, 1) ]

(* Maps over a cut axis

   A map over an axis cut one row per device is per-device code: [Rune.lanes]
   gathers every device's row, a sum over the lane axis closes as a fold over a
   cut axis does, and each device computes its lanes' [Rune.lane_index]. Its
   elements are small integers, so that every sum is exact in any order and a
   compiled call gives eager's bits. *)

let around = Rune.axis ()

(* Each lane's row scaled by the sum of every lane's rows, plus its index
   times [w]. *)
let per_device x w =
  Rune.vmap' ~axis:around
    (fun r ->
      let total = Nx.sum ~axes:[ 0 ] (Rune.lanes around r) in
      let index = Nx.cast f32 (Rune.lane_index around r) in
      Nx.add (Nx.mul r total) (Nx.mul index w))
    x

type mapped = { devices : int; rows : int; cols : int; seed : int }

let pp_mapped ppf c =
  Format.fprintf ppf "%d devices, %d rows of %d, seed %d" c.devices c.rows
    c.cols c.seed

(* One row per device over each set, uneven rows, an empty window, no row. *)
let mapped_forms =
  List.map
    (fun (devices, rows, cols) -> { devices; rows; cols; seed = 0 })
    [ (2, 2, 3); (3, 3, 1); (4, 4, 2); (3, 5, 2); (4, 2, 3); (2, 0, 4) ]

let mapped =
  drawn ~pp:pp_mapped (fun (c : mapped) seed -> { c with seed }) mapped_forms

let shard_map set c =
  cover "one row per device" (c.rows = c.devices);
  cover "uneven rows" (c.rows mod c.devices <> 0);
  cover "an empty window" (c.rows < c.devices);
  cover "three devices" (c.devices = 3);
  let x =
    Nx.place (at set (Split 0)) (integers ~seed:c.seed [| c.rows; c.cols |])
  in
  let w = Nx.place (at set On) (integers ~seed:(c.seed + 1) [| c.cols |]) in
  let eager = outcome (fun () -> per_device x w) in
  let key = Printf.sprintf "per-device %d %d %d" c.devices c.rows c.cols in
  let jit = compiled_as set key per_device x w in
  match (eager, jit) with
  | Value e, Value j ->
      equal ~msg:"placement" (placement ()) (Nx.placement e) (Nx.placement j);
      equal bits_t (bits e) (bits j)
  | _ -> equal (outcome_t bits_t) (omap bits eager) (omap bits jit)

(* Under a map over a cut axis, the lanes' indices lie where their rows lie,
   and so do those of a compiled call inside the map. *)
let indices set =
  let x = Nx.place (at set (Split 0)) (integers [| 4; 2 |]) in
  let index r = Rune.lane_index around r in
  let check name i =
    equal ~msg:(name ^ " placement") (placement ()) (at set (Split 0))
      (Nx.placement i);
    equal ~msg:name (array int32) [| 0l; 1l; 2l; 3l |]
      (Nx.to_array (Nx.place Nx.Host.on i))
  in
  check "map" (Rune.vmap' ~axis:around index x);
  check "map of a call" (Rune.vmap' ~axis:around (Rune.jit' index) x);
  (* Under forward mode the index reads its operand's primal. *)
  let forward r =
    let i, _ =
      Rune.jvp' (fun y -> Nx.cast f32 (Rune.lane_index around y)) r r
    in
    Nx.cast Nx.int32 i
  in
  check "map of a derivative" (Rune.vmap' ~axis:around forward x);
  (* An inner map's lane reads the outer map's index of its row. *)
  let inner = Rune.axis () in
  let nested =
    Rune.vmap' ~axis:around
      (fun r -> Rune.vmap' ~axis:inner (fun e -> index e) r)
      x
  in
  equal ~msg:"nested placement" (placement ()) (at set (Split 0))
    (Nx.placement nested);
  equal ~msg:"nested" (array int32)
    [| 0l; 0l; 1l; 1l; 2l; 2l; 3l; 3l |]
    (Nx.to_array (Nx.place Nx.Host.on nested))

(* Gradient accumulation by stacked partials: each device's gradient of its
   rows' loss, stacked along the lane axis, stays where its rows lie and moves
   nothing between devices; one sum over that axis closes them, to the
   gradient of the whole loss. The loss [Σ x w²] has the gradient [2 x w],
   exact on small integers. *)
let partials set =
  let x = Nx.place (at set (Split 0)) (integers [| 4; 3 |]) in
  let w = Nx.place (at set On) (integers ~seed:1 [| 3 |]) in
  let loss x w = Nx.sum (Nx.mul x (Nx.mul w w)) in
  let stacked x w =
    Rune.vmap' ~axis:around (fun x -> Rune.grad' (loss x) w) x
  in
  let step = Rune.jit T.(tensor @-> tensor @-> returns tensor) stacked in
  let before = Rune.evaluations () in
  let p = step x w in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal ~msg:"partials' placement" (placement ()) (at set (Split 0))
    (Nx.placement p);
  equal ~msg:"partials" bits_t (bits (stacked x w)) (bits p);
  let _, events =
    Rig.Profile.take (fun () -> ignore (Nx.to_array (step x w)))
  in
  let copied =
    List.fold_left
      (fun n -> function
        | Rig.Profile.Copy { src; dst; bytes; _ } when not (Rig.equal src dst)
          ->
            n + bytes
        | _ -> n)
      0 events
  in
  equal ~msg:"bytes between devices" int 0 copied;
  let accumulated x w = Nx.sum ~axes:[ 0 ] (stacked x w) in
  let g = compiled accumulated x w in
  let whole = Rune.grad' (loss x) w in
  equal (outcome_t bits_t) (Value (bits whole)) (omap bits g);
  match g with
  | Value g ->
      equal ~msg:"placement" (placement ()) (Nx.placement whole)
        (Nx.placement g)
  | Raised _ -> ()

(* A data-parallel step written as per-device code, each device's loss offset
   by its lane's index and gathered by a sum over the lanes, and one that
   accumulates stacked partial gradients, each take programs that do not grow
   over 2, 4, 8 and 16 software devices, as the data-parallel step above does.
   Their widths are that step's none, so that no program of one is the
   other's. *)
let mapped_programs n =
  let module S = (val Nx.devices (Array.to_list (Array.sub sixteen 0 n))) in
  let hidden = 48 + n in
  let x = Nx.place (Nx.Placement.split ~axis:0 S.v) (value [| n; 4; 32 |]) in
  let on = Nx.Placement.on S.v in
  let w1 = Nx.place on (value ~seed:1 [| 32; hidden |]) in
  let w2 = Nx.place on (value ~seed:2 [| hidden; 4 |]) in
  let loss x (w1, w2) =
    let y = Nx.matmul (Nx.tanh (Nx.matmul x w1)) w2 in
    Nx.add y (Nx.cast f32 (Rune.lane_index around x))
  in
  let descend (w1, w2) (g1, g2) =
    (Nx.sub w1 (Nx.mul_s g1 0.1), Nx.sub w2 (Nx.mul_s g2 0.1))
  in
  let per_device x w =
    let total w =
      let lane x =
        let y = loss x w in
        Nx.sum (Rune.lanes around (Nx.mean (Nx.mul y y)))
      in
      Nx.sum (Rune.vmap' ~axis:around lane x)
    in
    descend w (Rune.grad T.(pair tensor tensor) total w)
  in
  let accumulated x w =
    let lane x =
      Rune.grad T.(pair tensor tensor)
        (fun w ->
          let y = loss x w in
          Nx.mean (Nx.mul y y))
        w
    in
    let g1, g2 =
      Rune.vmap T.(tensor @-> returns (pair tensor tensor)) ~axis:around lane x
    in
    descend w (Nx.sum ~axes:[ 0 ] g1, Nx.sum ~axes:[ 0 ] g2)
  in
  let count f =
    let evaluated = Rune.evaluations () in
    let step =
      Rune.jit
        T.(tensor @-> pair tensor tensor @-> returns (pair tensor tensor))
        f
    in
    let programs = keys (fun () -> ignore (step x (w1, w2))) in
    Compiled.here ();
    equal ~msg:"calls evaluated" int evaluated (Rune.evaluations ());
    programs
  in
  let per_device = count per_device in
  (per_device, count accumulated)

(* Partials over a cut axis

   A fold, a scan, a gather or a scatter over an axis cut across devices
   computes by partials, each device over its tile of the axis, and gives
   eager's placement and bits. Each device's positions in the whole axis are
   its tile's start, and each device stores its part of a closing into the
   whole at its part's start, both of which each device's call binds: every
   such operation makes programs that do not grow over 2, 4 and 8 software
   devices ({!flat}). Each cut is even, so each device's tiles have one shape;
   the other axis's width depends on [n], so that no two counts share a
   program. A tile holds six rows: their bytes are a whole number of 16-byte
   runs, so that every device's piece of the operand lies at one alignment,
   and they are no count of devices, so that a tile's scan is never the
   program of the scan of the tiles' totals. The elements are small integers,
   so that every sum is exact in any order. *)

let positions ~seed ~bound shape =
  let n = Array.fold_left ( * ) 1 shape in
  Nx.create Nx.int64 shape
    (Array.init n (fun i -> Int64.of_int (((seed * 7) + (i * 5)) mod bound)))

(* Each operation's programs over [n] devices ({!keys}), in order. *)
let partial_programs n =
  let module S = (val Nx.devices (Array.to_list (Array.sub sixteen 0 n))) in
  let rows = 6 * n and width = 2 + n in
  let cut = Nx.Placement.split ~axis:0 S.v and on = Nx.Placement.on S.v in
  let x = Nx.place cut (integers [| rows; width |]) in
  let along = Nx.place on (positions ~seed:1 ~bound:rows [| 3; width |]) in
  let cut_positions =
    Nx.place cut (positions ~seed:2 ~bound:rows [| rows; width |])
  in
  let target = Nx.place on (integers ~seed:3 [| rows; width |]) in
  let updates = Nx.place on (integers ~seed:4 [| 3; width |]) in
  let ops =
    [
      ("argmax", fun x -> Nx.cast f32 (Nx.argmax ~axis:0 x));
      ("cumsum", fun x -> Nx.cumsum ~axis:0 x);
      ("cummax's tangent", fun x -> snd (Rune.jvp' (Nx.cummax ~axis:0) x x));
      ("cummax's gradient", Rune.grad' (fun x -> Nx.sum (Nx.cummax ~axis:0 x)));
      ("take_along_axis", fun x -> Nx.take_along_axis ~axis:0 along x);
      ( "scatter ~combine:Add",
        fun x -> Nx.scatter ~combine:Add ~axis:0 cut_positions x target );
      ("scatter", fun x -> Nx.scatter ~axis:0 along updates x);
      ("sum", fun x -> Nx.sum ~axes:[ 0 ] x);
    ]
  in
  List.map
    (fun (name, f) ->
      let evaluated = Rune.evaluations () in
      let y = ref None in
      let made = keys (fun () -> y := Some (Rune.jit' f x)) in
      Compiled.here ();
      equal
        ~msg:(name ^ ": calls evaluated")
        int evaluated (Rune.evaluations ());
      let y = Option.get !y and e = f x in
      equal ~msg:(name ^ ": placement") (placement ()) (Nx.placement e)
        (Nx.placement y);
      equal ~msg:name bits_t (bits e) (bits y);
      (name, made))
    ops

(* Values on an io device

   An io device computes nothing: a program with a value on it evaluates, and
   a value on it is copied to where an operation computes, as eagerly. *)

module Disk = (val Nx.devices [ Rig_disk.device ])
module Io = (val Nx.devices [ m 3; Rig_disk.device ])

(* Emissions

   An emission of a program over several devices is offered as eagerly, at
   its placement, once per site, and the program compiles. *)

let offers p f =
  match Rune.Probe.collect p f with
  | Ok _, rows -> rows
  | Error (e, bt), _ -> Printexc.raise_with_backtrace e bt

let same_offers eager jit =
  equal ~msg:"offers" int (List.length eager) (List.length jit);
  List.iter2
    (fun e j ->
      equal ~msg:"placement" (placement ()) (Nx.placement e) (Nx.placement j);
      equal ~msg:"offer" bits_t (bits e) (bits j))
    eager jit

let emitted set c =
  cover_windows c;
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let p, g =
    kept set.emits (form_key "emitted" c) (fun () ->
        let p = Rune.Probe.make T.tensor in
        let f x =
          Rune.Probe.emit p (Nx.mul x x);
          Nx.add x x
        in
        (p, f))
  in
  let jitted =
    kept set.calls (form_key "emitted" c) (fun () ->
        let j = Rune.jit T.(tensor @-> returns tensor) g in
        fun x _ -> j x)
  in
  let eager = offers p (fun () -> g x) in
  let before = Rune.evaluations () in
  let jit = offers p (fun () -> jitted x x) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  same_offers eager jit

(* Rows cut inside a row, whole on each device or on one, of the loops' forms,
   whose steps' emissions each device makes of its own piece. *)
let emitted_forms = List.filter (fun c -> not (along_rows c)) loop_forms
let emitted_cases = drawn ~pp:pp_loop_case seeded_loop emitted_forms

let emitted_scan set (c : loop_case) =
  cover "rows cut inside a row"
    (match c.rows with Split a -> a > 0 | _ -> false);
  let xs =
    Nx.place (at set c.rows)
      (value ~seed:(c.lseed + 1) (Array.append [| row_count |] c.lshape))
  in
  let key = Format.asprintf "%a" pp_loop_case { c with lseed = 0 } in
  let p, f =
    kept set.scan_emits key (fun () ->
        let p = Rune.Probe.make T.tensor in
        let step carry row =
          Rune.Probe.emit p (Nx.mul row row);
          (Nx.add carry row, row)
        in
        (p, fun xs -> Rune.scan' step ~init:(Nx.get [ 0 ] xs) xs))
  in
  let eager = offers p (fun () -> f xs) in
  let before = Rune.evaluations () in
  let s = T.(tensor @-> returns (pair tensor tensor)) in
  let jitted =
    kept set.pairs ("emitted scan, " ^ key) (fun () ->
        let j = Rune.jit s f in
        fun xs _ -> j xs)
  in
  let jit = offers p (fun () -> jitted xs xs) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  same_offers eager jit

(* What stays declined

   Over a set without kernels, nothing evaluates a declined program: the call
   raises, naming the decline. *)

(* An emission or a check in a branch stays declined: evaluated on software
   devices, named on a set without kernels. *)
let declined_branches () =
  let x = Nx.place (Two.split ~axis:0) (value [| 4 |]) in
  let i = Nx.place Two.on (Nx.scalar Nx.int32 0l) in
  let f i x =
    Rune.switch T.tensor i
      [
        (fun () ->
          Nx.check T.tensor (Nx.less_s x 2.) x (fun _ _ -> Exit);
          x);
        (fun () -> x);
      ]
  in
  let s = T.(tensor @-> tensor @-> returns tensor) in
  let before = Rune.evaluations () in
  ignore (Nx.to_array (Nx.place Nx.Host.on (Rune.jit s f i x)));
  greater ~msg:"evaluated" int ~than:0 (Rune.evaluations () - before);
  let p = Rune.Probe.make T.tensor in
  let g i x =
    Rune.switch T.tensor i
      [
        (fun () ->
          Rune.Probe.emit p x;
          x);
        (fun () -> x);
      ]
  in
  let before = Rune.evaluations () in
  ignore (Rune.Probe.collect p (fun () -> Rune.jit s g i x));
  greater ~msg:"an emission in a branch is evaluated" int ~than:0
    (Rune.evaluations () - before)

let declined () =
  let at = Bare.split ~axis:0 in
  let xs = Nx.place at (value [| 3; 2 |]) in
  let f xs =
    let init = Nx.sum ~axes:[ 0 ] xs in
    fst (Rune.scan' (fun c x -> (Nx.add c x, x)) ~init xs)
  in
  raises_match
    (Exn.invalid_arg ~sub:"the compiler declines this program")
    (fun () -> Rune.jit' f xs)

(* Checks

   A check over the devices of a set, one or several, fails as eager
   computation does, whichever device holds the data: the first false flag in
   C order of the whole value, the data's element there, the first failing
   check of the program. It compiles. *)

type check_case = {
  cn : int;
  cshape : int array;
  flags : cut;
  cdata : cut;
  falses : int list;
}

let pp_check_case ppf c =
  Format.fprintf ppf "%d devices, shape %a, flags %a, data %a, false at [%s]"
    c.cn Operand.pp_shape c.cshape pp_cut c.flags pp_cut c.cdata
    (String.concat "; " (List.map string_of_int c.falses))

let check_examples =
  let mesh_xy = Mesh (0, 1) and mesh_yx = Mesh (1, 0) in
  let c cn cshape flags cdata falses = { cn; cshape; flags; cdata; falses } in
  [
    (* Passing, and an empty value, cut across devices. *)
    c 2 [| 4 |] (Split 0) (Split 0) [];
    c 2 [| 0; 3 |] (Split 1) (Split 1) [];
    (* The first false on either side of a cut, data cut alike. *)
    c 2 [| 8 |] (Split 0) (Split 0) [ 6 ];
    c 2 [| 8 |] (Split 0) (Split 0) [ 1; 6 ];
    (* A 2 x 2 mesh in both axis orders, the first false in C order not the
       first device's. *)
    c 4 [| 4; 4 |] mesh_xy mesh_xy [ 3; 4; 10 ];
    c 4 [| 4; 4 |] mesh_yx mesh_yx [ 3; 4; 10 ];
    (* Data whole on each device, on one device or cut otherwise. *)
    c 4 [| 4; 4 |] mesh_xy On [ 7 ];
    c 4 [| 4; 4 |] mesh_xy (Device 2) [ 7 ];
    c 4 [| 4; 4 |] mesh_yx mesh_xy [ 7 ];
    c 2 [| 6 |] (Split 0) (Device 1) [ 1 ];
    c 2 [| 6; 4 |] (Split 0) (Split 1) [ 5 ];
    (* Cut along an inner axis: the first false in C order lies on the second
       device, the first device's false after it. *)
    c 3 [| 2; 5 |] (Split 1) (Split 1) [ 3; 6 ];
    (* One flag, whole on each device. *)
    c 3 [||] On (Device 1) [ 0 ];
    c 4 [| 3 |] On On [ 1; 2 ];
    (* A set of one device. *)
    c 1 [| 3; 2 |] (Split 1) On [ 4 ];
  ]

(* An example's form, its shape and placements, with flags false at up to three
   drawn positions: the flags are an argument, so each form compiles once. *)
let check_cases =
  let open Gen in
  with_pp pp_check_case
    (let* c = of_list check_examples in
     let n = Array.fold_left ( * ) 1 c.cshape in
     let+ falses =
       if n = 0 then constant []
       else list ~size:(int_range 0 3) (int_range 0 (n - 1))
     in
     { c with falses })

let index_text i =
  String.concat "," (Array.to_list (Array.map string_of_int i))

(* A check's failure as its index and datum, in a [Failure]. *)
let check_fail (type d) (idx : int array) (v : (float, _, d) Nx.t) =
  let d = Nx.item [] (Nx.place Nx.Host.on v) in
  Failure (Printf.sprintf "%s: %h" (index_text idx) d)

type 'a check_outcome = Passed of 'a | Failed of string

let pp_outcome pp ppf = function
  | Passed a -> pp ppf a
  | Failed s -> Format.fprintf ppf "raised %s" s

let check_outcome_t =
  Testable.make
    ~pp:(pp_outcome (Testable.pp bits_t))
    ~equal:(fun a b ->
      match (a, b) with
      | Passed a, Passed b -> Testable.equal bits_t a b
      | Failed a, Failed b -> String.equal a b
      | _ -> false)

(* The outcome of [f ()] once its check, here read at a wait, has been read:
   its value's bits, or its failure. A later failure still pending on the
   result's set, an eager second check's, is raised and set aside, so that
   the next call starts with none. *)
let waited f =
  let rec drain y =
    match Nx.sync y with () -> () | exception Failure _ -> drain y
  in
  match f () with
  | y -> (
      match Nx.place Nx.Host.on y with
      | h ->
          drain y;
          Passed (bits h)
      | exception Failure s ->
          drain y;
          Failed s)
  | exception Failure s -> Failed s

let cut_devices c =
  match c with
  | Mesh _ | Split _ | On -> true
  | Device _ -> false

let checked_case set c =
  cover "passes" (c.falses = []);
  cover "a cut across devices" (cut_devices c.flags && c.cn > 1);
  cover "a cut along an inner axis"
    (c.cn > 1 && match c.flags with Split a -> a > 0 | Mesh _ -> true | _ -> false);
  cover "a mesh" (match c.flags with Mesh _ -> true | _ -> false);
  cover "a set of one device" (c.cn = 1);
  cover "data apart from the flags" (c.flags <> c.cdata);
  cover "the first false on a mesh, in two tiles"
    (match c.flags with Mesh _ -> List.length c.falses >= 2 | _ -> false);
  let n = Array.fold_left ( * ) 1 c.cshape in
  let flags =
    Nx.create Nx.bool c.cshape
      (Array.init n (fun i -> not (List.mem i c.falses)))
  in
  let d = value c.cshape in
  let ok = Nx.place (at set c.flags) flags in
  let data = Nx.place (at set c.cdata) d in
  let f ok data =
    Nx.check T.tensor ok data check_fail;
    Nx.add data data
  in
  let eager = waited (fun () -> f ok data) in
  let before = Rune.evaluations () in
  let key = Format.asprintf "%a" pp_check_case { c with falses = [] } in
  let g =
    kept set.checks key (fun () ->
        Rune.jit T.(tensor @-> tensor @-> returns tensor) f)
  in
  let jit = waited (fun () -> g ok data) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal check_outcome_t eager jit

(* Two checks made in order fail as the first made, wherever each lies. *)
let two_checks set =
  let check_at a i msg d =
    let n = 4 in
    let flags = Nx.create Nx.bool [| n |] (Array.init n (fun k -> k <> i)) in
    Nx.check T.unit (Nx.place (at set a) flags) ()
      (fun _ () -> Failure msg)
    |> ignore;
    d
  in
  let run a b =
    let d = value [| 4 |] in
    let x = Nx.place (at set On) d in
    let f _ x =
      let x = check_at (Split 0) a "first" x in
      check_at (Split 0) b "second" x
    in
    let eager = waited (fun () -> f () x) in
    let jit =
      waited (fun () ->
          Rune.jit T.(unit @-> tensor @-> returns tensor) f () x)
    in
    equal check_outcome_t eager jit
  in
  run 3 0;
  run 0 3;
  run (-1) 1

(* Elementwise exact functions, gradients of rules and remats over several
   devices *)

let exact_compare eager jit =
  match (eager, jit) with
  | Value e, Value j ->
      equal ~msg:"placement" (placement ()) (Nx.placement e) (Nx.placement j);
      equal bits_t (bits e) (bits j)
  | _ -> equal (outcome_t bits_t) (omap bits eager) (omap bits jit)

(* A custom_vjp and a custom_jvp whose functions and rules are exact: compiled
   over several devices their values and derivatives are eager's bits. *)
let customs set c =
  cover_windows c;
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let square =
    Rune.custom_vjp T.tensor T.tensor (fun x ->
        (Nx.mul x x, fun ct -> Nx.mul_s ct 3.))
  in
  let forward =
    Rune.custom_jvp T.tensor T.tensor (fun x ->
        (Nx.mul x x, fun t -> Nx.mul_s t 3.))
  in
  let f x _ = Nx.add (square x) (forward x) in
  let key name = form_key name c in
  exact_compare
    (outcome (fun () -> f x x))
    (compiled_as set (key "custom rules") f x x);
  let d x _ = Rune.grad' (fun x -> Nx.sum (square x)) x in
  exact_compare
    (outcome (fun () -> d x x))
    (compiled_as set (key "custom_vjp's gradient") d x x);
  let t = Nx.ones_like x in
  let jv x t = snd (Rune.jvp' forward x t) in
  exact_compare
    (outcome (fun () -> jv x t))
    (compiled_as set (key "custom_jvp's tangent") jv x t)

(* A remat's value and gradient compiled over several devices are eager's. *)
let remats set c =
  cover_windows c;
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let g = Rune.remat T.(tensor @-> returns tensor) (fun x -> Nx.mul x x) in
  let f x _ = Nx.add (g x) x in
  exact_compare
    (outcome (fun () -> f x x))
    (compiled_as set (form_key "remat" c) f x x);
  let d x _ = Rune.grad' (fun x -> Nx.sum (g x)) x in
  exact_compare
    (outcome (fun () -> d x x))
    (compiled_as set (form_key "remat's gradient" c) d x x)

(* A root is its solution, and one stated to be a computation's result has the
   computation's gradient. *)
let states set c =
  cover_windows c;
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let f x _ =
    Rune.root T.tensor
      ~linear_solve:(fun _ b -> b)
      ~residual:(fun y -> Nx.sub y (Nx.mul x x))
      (fun () -> Nx.neg x)
  in
  exact_compare
    (outcome (fun () -> f x x))
    (compiled_as set (form_key "a root" c) f x x);
  let d x y = Rune.grad' (fun x -> Nx.sum (f x y)) x in
  exact_compare
    (outcome (fun () -> d x x))
    (compiled_as set (form_key "a root's gradient" c) d x x)

(* A call of a compiled function and a custom transpose's application inside
   a compiled function run as eagerly. *)
let calls set c =
  cover_windows c;
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let g = Rune.jit' (fun x -> Nx.mul x x) in
  let linear =
    Rune.custom_transpose T.tensor T.tensor
      (fun v -> Nx.mul_s v 2.)
      ~transpose:(fun w -> Nx.mul_s w 2.)
  in
  let f x _ = Nx.add (g x) (linear x) in
  exact_compare
    (outcome (fun () -> f x x))
    (compiled_as set (form_key "calls" c) f x x)

(* A check inside a remat or a custom rule, compiled over several devices,
   raises as eagerly: first false in C order of the whole value and eager's
   datum. *)
let nested_check set =
  let ok =
    Nx.place (at set (Split 0))
      (Nx.create Nx.bool [| 4 |] [| true; true; false; true |])
  in
  let d =
    Nx.place (at set (Split 0)) (Nx.create f32 [| 4 |] [| 1.; 2.; 3.; 4. |])
  in
  let checked ok d =
    Nx.check T.tensor ok d check_fail;
    d
  in
  let r =
    Rune.remat T.(tensor @-> tensor @-> returns tensor) checked
  in
  let c = Rune.custom_jvp T.(pair tensor tensor) T.tensor
      (fun (ok, d) ->
        (checked ok d, fun (_, dd) -> dd))
  in
  let f1 ok d = Nx.add (r ok d) d in
  let f2 ok d = Nx.add (c (ok, d)) d in
  let jit f =
    waited (fun () -> Rune.jit T.(tensor @-> tensor @-> returns tensor) f ok d)
  in
  equal check_outcome_t (waited (fun () -> f1 ok d)) (jit f1);
  equal check_outcome_t (waited (fun () -> f2 ok d)) (jit f2)

(* A passing check over flags cut across [n] devices moves what nx.mli's
   preamble lists: each device's partial of the flags' reduction, a flag and
   an [int64] position, to each other device, and of a datum only its element
   at the first false. Of a datum cut as the flags are, the gather's partial
   of that element moves from each device to the one that checks; of a datum
   on another device, the element moves there once. *)
let check_moves set =
  let n = List.length (Nx.Devices.to_list set.s) and k = 1024 in
  let ok = Nx.place (at set (Split 0)) (Nx.full Nx.bool [| k |] true) in
  let f ok d =
    Nx.check T.tensor ok d check_fail;
    Nx.neg d
  in
  let s = T.(tensor @-> tensor @-> returns tensor) in
  let partials = n * (n - 1) * (1 + 8) in
  let moved where elements =
    let d = Nx.place (at set where) (value [| k |]) in
    (* The first call compiles and copies constants: the second is the one
       measured. *)
    ignore (Nx.to_array (Nx.place Nx.Host.on (Rune.jit s f ok d)));
    let run () =
      ignore (Nx.to_array (Nx.place Nx.Host.on (Rune.jit s f ok d)))
    in
    at_most ~msg:"bytes copied" int ~than:(partials + (4 * elements))
      (moved_bytes run)
  in
  moved (Split 0) (n - 1);
  moved (Device 1) 1

(* Additions to a total compiled over several devices give eager's bits and
   placement of the running value, wherever the running value starts. A
   running value placed where no sum with the additions exists raises as
   eagerly. *)
let totals set c =
  cover_windows c;
  cover "the running value elsewhere" (c.x <> c.y);
  let x = Nx.place (at set c.x) (value ~seed:c.seed c.shape) in
  let t = Rune.Total.make () in
  let init = Nx.place (at set c.y) (Nx.zeros f32 c.shape) in
  let f x =
    Rune.Total.add t (Nx.mul x x);
    Rune.Total.add t x;
    x
  in
  let eager = outcome (fun () -> Rune.Total.collect t ~init (fun () -> f x)) in
  let before = Rune.evaluations () in
  let jit =
    outcome (fun () -> Rune.Total.collect t ~init (fun () -> Rune.jit' f x))
  in
  if Nx.Placement.equal (Nx.placement init) (Nx.placement x) then begin
    Compiled.here ();
    equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before)
  end;
  match (eager, jit) with
  | Value (a, e), Value (b, j) ->
      equal ~msg:"result" bits_t (bits a) (bits b);
      equal ~msg:"placement" (placement ()) (Nx.placement e) (Nx.placement j);
      equal bits_t (bits e) (bits j)
  | Raised _, Raised _ -> ()
  | Value _, Raised m -> fail ("compiled raised: " ^ m)
  | Raised m, Value _ -> fail ("eager raised: " ^ m)

(* A check in a program of no arguments and no results, over several devices,
   has no set to issue a call's check on: it evaluates, as eagerly. *)
let no_value set =
  let ok =
    Nx.place (at set (Split 0))
      (Nx.create Nx.bool [| 4 |] [| true; false; true; true |])
  in
  let run f =
    match
      f ();
      Nx.sync ok
    with
    | () -> "passed"
    | exception Failure s -> s
  in
  let g () = Nx.check T.unit ok () (fun _ () -> Failure "failed") in
  equal string (run g) (run (Rune.jit T.(unit @-> returns unit) g))

(* A check in a loop's step keeps declining: evaluated on software devices. *)
let in_loops set =
  let x = Nx.place (at set (Split 0)) (Nx.ones f32 [| 4 |]) in
  let xs = Nx.place (at set (Split 1)) (Nx.ones f32 [| 2; 4 |]) in
  let check_step c row =
    Nx.check T.tensor (Nx.greater_s row 0.) row check_fail;
    (Nx.add c row, row)
  in
  let f xs _ = fst (Rune.scan' check_step ~init:x xs) in
  let before = Rune.evaluations () in
  let jit () = Rune.jit T.(tensor @-> tensor @-> returns tensor) f xs x in
  exact_compare (outcome (fun () -> f xs x)) (outcome jit);
  greater ~msg:"a loop's check is evaluated" int ~than:0
    (Rune.evaluations () - before)

(* Switches

   A switch over several devices compiles: its index lies whole on the
   program's device or whole on another, and one branch computes, its pieces
   each device's. It gives eager's bits and placement, and computes nothing
   for a branch not taken. *)

type switch_case = {
  sn : int;
  sshape : int array;
  scut : cut;
  index_at : cut;
  taken : int;
}

let pp_switch_case ppf c =
  Format.fprintf ppf "%d devices, shape %a, x %a, index %a, branch %d" c.sn
    Operand.pp_shape c.sshape pp_cut c.scut pp_cut c.index_at c.taken

let switch_examples =
  let c sn sshape scut index_at taken =
    { sn; sshape; scut; index_at; taken }
  in
  [
    (* Each branch, over two devices and a mesh, the index on every kind of
       placement, with even, uneven and empty windows. *)
    c 2 [| 4 |] (Split 0) On 0;
    c 2 [| 4 |] (Split 0) (Device 1) 1;
    c 3 [| 7 |] (Split 0) (Device 0) 2;
    c 4 [| 2; 6 |] (Mesh (0, 1)) (Device 3) 1;
    c 2 [| 0 |] (Split 0) On 0;
    (* On a device apart, out of range. *)
    c 3 [| 4 |] (Device 2) (Device 0) 1;
    c 2 [| 4 |] (Split 0) On 7;
    c 2 [| 4 |] (Split 0) On (-1);
  ]

(* An example's form, its shape and placements, with a drawn branch inside or
   outside the three: the index is an argument, so each form compiles once. *)
let switch_cases =
  let open Gen in
  with_pp pp_switch_case
    (let* c = of_list switch_examples in
     let+ taken =
       frequency [ (4, int_range 0 2); (1, constant 7); (1, constant (-1)) ]
     in
     { c with taken })

let switch_branches (x : (float, Nx.float32_elt, 'd) Nx.t) =
  [
    (fun () -> Nx.neg x);
    (fun () -> Nx.mul_s x 2.);
    (fun () -> Nx.add x x);
  ]

let same_switch eager jit =
  match (eager, jit) with
  | Value e, Value j ->
      equal ~msg:"placement" (placement ()) (Nx.placement e) (Nx.placement j);
      equal bits_t (bits e) (bits j)
  | _ -> equal (outcome_t bits_t) (omap bits eager) (omap bits jit)

(* An evaluation that must compile, read at a wait so that a deferred failure
   surfaces; its failure's message, the index out of range, is [Raised]. *)
let compile_read f =
  let before = Rune.evaluations () in
  let r = outcome f in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  r

let switched set c =
  cover "taken inside the branches" (c.taken >= 0 && c.taken < 3);
  cover "an index out of range" (c.taken < 0 || c.taken >= 3);
  cover "x cut across devices"
    (match c.scut with Split _ | Mesh _ -> true | _ -> false);
  cover "an index on another device"
    (match c.index_at with Device k -> k > 0 | _ -> false);
  let x = Nx.place (at set c.scut) (value c.sshape) in
  let i =
    Nx.place (at set c.index_at) (Nx.scalar Nx.int32 (Int32.of_int c.taken))
  in
  let f i x = Rune.switch T.tensor i (switch_branches x) in
  let eager = outcome (fun () -> f i x) in
  let key = Format.asprintf "%a" pp_switch_case { c with taken = 0 } in
  let g =
    kept set.switches key (fun () ->
        Rune.jit T.(tensor @-> tensor @-> returns tensor) f)
  in
  let jit =
    compile_read (fun () ->
        let y = g i x in
        ignore (Nx.to_array (Nx.place Nx.Host.on y));
        y)
  in
  same_switch eager jit

(* A branch not taken computes nothing: the move in the other branch's work
   happens only when it runs. *)
let untaken (type d) (set : d set) =
  let x = Nx.place (at set (Split 0)) (value [| 8 |]) in
  let f i x =
    Rune.switch T.tensor i
      [
        (fun () -> Nx.neg x);
        (* A sum over the cut axis closes across devices. *)
        (fun () -> Nx.add x (Nx.sum x));
      ]
  in
  let s = T.(tensor @-> tensor @-> returns tensor) in
  let step = Rune.jit s f in
  let index k = Nx.place (at set On) (Nx.scalar Nx.int32 k) in
  ignore (Nx.to_array (Nx.place Nx.Host.on (step (index 0l) x)));
  let moved k =
    moved_bytes (fun () ->
        ignore (Nx.to_array (Nx.place Nx.Host.on (step (index k) x))))
  in
  equal ~msg:"the branch not taken moves nothing" int 0 (moved 0l);
  Compiled.here ();
  greater ~msg:"the taken branch moves its window" int ~than:0 (moved 1l)

(* A map whose lanes take a switch's branches apart, its lanes cut across
   devices: the branches' results lie apart there, so the call is evaluated,
   with eager's values. *)
let lane_switch set =
  let x = Nx.place (at set (Split 0)) (value [| 4 |]) in
  let f x _ =
    Rune.vmap'
      (fun xi ->
        Rune.cond T.tensor (Nx.greater_s xi 0.)
          (fun () -> Nx.neg xi)
          (fun () -> xi))
      x
  in
  let eager = outcome (fun () -> f x x) in
  let jit =
    outcome (fun () ->
        let s = T.(tensor @-> tensor @-> returns tensor) in
        Rune.jit s f x x)
  in
  same_switch eager jit

(* A switch inside a scan's step, and one nested in a branch, as eagerly. *)
let nested_switch set =
  let x = Nx.place (at set (Split 0)) (value [| 6 |]) in
  let xs = Nx.place (at set (Split 1)) (value ~seed:1 [| 3; 6 |]) in
  let step (i, c) r =
    let c' =
      Rune.switch T.tensor i
        [ (fun () -> Nx.add c r); (fun () -> Nx.mul c r) ]
    in
    ((Nx.sub (Nx.scalar_like i 1l) i, c'), c')
  in
  let s = T.(tensor @-> tensor @-> returns (pair tensor tensor)) in
  let f x xs =
    let i0 = Nx.place (at set On) (Nx.scalar Nx.int32 0l) in
    let (_, c), ys =
      Rune.scan T.(pair tensor tensor) T.tensor T.tensor step ~init:(i0, x) xs
    in
    let inner =
      Rune.switch T.tensor i0
        [
          (fun () -> Rune.switch T.tensor i0 [ (fun () -> c); (fun () -> x) ]);
          (fun () -> c);
        ]
    in
    (inner, ys)
  in
  let eager = f x xs in
  let before = Rune.evaluations () in
  let jit = Rune.jit s f x xs in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal ~msg:"carry" bits_t (bits (fst eager)) (bits (fst jit));
  equal ~msg:"rows" bits_t (bits (snd eager)) (bits (snd jit))

(* [xs] in a file of the disk, on [set]. *)
let on_disk (type d) (set : d Nx.Devices.t) xs =
  let n = Array.length xs in
  let path = Filename.temp_file "rune-io-" ".bin" in
  Sys.remove path;
  let b =
    match Rig_disk.create_file path (n * 4) with
    | Ok f -> Rig_disk.buffer f
    | Error why -> failf "create_file: %s" why
  in
  Sys.remove path;
  let x = Nx.create f32 [| n |] xs in
  if n > 0 then
    Rig.Buffer.copy ~src:(Nx.Repr.read ~by:"test" x Nx_array.buffer) ~dst:b;
  Nx.Repr.of_array set
    (Nx_array.v f32 (Nx_array.Layout.contiguous (Iarray.of_list [ n ])) b)

let io_xs = Array.init 8 (fun i -> Float.of_int (i * i))
let io_ys = Array.init 8 (fun i -> Float.of_int i -. 2.5)

(* A set with a device that computes nothing has no kernels, so the call
   raises as eager computation does. *)
let io_argument () =
  Compiled.here ();
  let at = Nx.Placement.device Io.v (m 3) in
  let f x y = Nx.add x (Nx.place at y) in
  let x = Nx.place at (Nx.create f32 [| 8 |] io_xs) in
  let y = on_disk Io.v io_ys in
  raises_match (Exn.invalid_arg ~sub:"has no kernels") (fun () -> f x y);
  raises_match (Exn.invalid_arg ~sub:"computes nothing") (fun () ->
      Rune.jit T.(tensor @-> tensor @-> returns tensor) f x y)

(* A dead constant over several devices that a compiled function returns
   raises at the call, naming the entry point. *)
let dead_constant () =
  let at = Two.split ~axis:0 in
  let x = Nx.place at (value [| 4 |]) in
  let returned () =
    let c = Nx.place at (value [| 4 |]) in
    fun _ ->
      ignore (Nx.donate c);
      c
  in
  raises_match
    (Exn.invalid_arg ~sub:"Rune.jit': float32 [4] was donated")
    (fun () -> Rune.jit' (returned ()) x)

(* A constant cut over two devices is read at the trace and kept: one the
   function reads and then donates computes as eagerly. *)
let kept_constant () =
  Compiled.here ();
  let at = Two.split ~axis:0 in
  let c () = Nx.place at (value ~seed:1 [| 4 |]) in
  let late c x =
    let y = Nx.add x c in
    ignore (Nx.donate c);
    y
  in
  let x () = Nx.place at (value [| 4 |]) in
  let host y = Nx.to_array (Nx.place Nx.Host.on y) in
  equal ~msg:"read, then donated" (array float_exact)
    (host (late (c ()) (x ())))
    (host (Rune.jit' (late (c ())) (x ())))

(* A constant cut over two devices that its caller donates after a call is
   the one that call read, at a new layout of the key too. *)
let kept_after_call () =
  Compiled.here ();
  let at = Two.split ~axis:0 in
  let x () = Nx.place at (value [| 4 |]) in
  let host y = Nx.to_array (Nx.place Nx.Host.on y) in
  let k = Nx.place at (value ~seed:1 [| 4 |]) in
  let expected = host (Nx.add (x ()) k) in
  let g = Rune.jit' (fun x -> Nx.add x k) in
  equal ~msg:"the first call" (array float_exact) expected (host (g (x ())));
  ignore (Nx.donate k);
  (* The first column of a [4; 2] value, which holds [x ()]'s elements. *)
  let column =
    let wide = Nx.stack ~axis:1 [ value [| 4 |]; value ~seed:2 [| 4 |] ] in
    Nx.slice [ Nx.A; Nx.I 0 ] (Nx.place (Two.split ~axis:0) wide)
  in
  equal ~msg:"a strided argument" (array float_exact) expected
    (host (g column))

(* A host capture that a compiled function and a compiled function it calls
   both place on the device where they compute is copied there once, as one
   function that places it twice copies it: whether the inner one is traced
   inside the outer's trace or before it. *)
let nested_upload () =
  let at = Nx.Placement.device One.v (m 0) in
  let n = 1024 in
  let c = value [| n |] and x = Nx.place at (value ~seed:1 [| n |]) in
  let s = T.(tensor @-> returns tensor) in
  let on_device (r, _) = Rig.equal r (m 0) in
  Compiled.here ();
  let bytes f = snd (List.find on_device (Rune.footprint s f x)) in
  let expected =
    bytes (fun x -> Nx.add (Nx.mul x (Nx.place at c)) (Nx.place at c))
  in
  let outer inner x = Nx.add (inner x) (Nx.place at c) in
  let inner () = Rune.jit' (fun x -> Nx.mul x (Nx.place at c)) in
  equal ~msg:"traced inside" int expected (bytes (outer (inner ())));
  let first = inner () in
  ignore (first x);
  equal ~msg:"traced before" int expected (bytes (outer first))

let io_capture () =
  let y = on_disk Disk.v io_ys in
  let at = Two.split ~axis:0 in
  let x = Nx.place at (Nx.create f32 [| 8 |] io_xs) in
  let r = Rune.jit' (fun x -> Nx.add x (Nx.place at y)) x in
  let expected =
    Nx.add (Nx.create f32 [| 8 |] io_xs) (Nx.create f32 [| 8 |] io_ys)
  in
  equal (array float_exact) (Nx.to_array expected)
    (Nx.to_array (Nx.place Nx.Host.on r))

let () =
  exit
    (run "Rune.jit over several devices"
       [
         group "compiled programs"
           [
             test "a capture is copied once across nested programs"
               nested_upload;
             test "constants placed whole on each device copy once" (fun () ->
                 Compiled.here ();
                 over 2 { law = placed_constants });
             Windtrap.cases ~id:fst
               "an assembly on one device gives eager's bits" assembly_rows
               assembled;
             test "crossed assemblies of computed pieces give eager's bits"
               (fun () ->
                 Compiled.here ();
                 over 2 { law = crossed });
             Windtrap.cases ~id:fst
               "an assembly of a value at two regions gives eager's bits"
               repeats repeated;
             test "a view over its background is selected on each device"
               cut_selection;
             test
               "constant pieces apart over their background are selected on \
                each device"
               cut_constant_pieces;
             test "a value stored for a loop is computed into its result"
               stored_for_a_loop;
           ];
         group "several devices"
           [
             group "a compiled call gives eager's placement and values"
               [
                 prop ~count:30 ~examples:forms "elementwise, bit for bit" cases
                   (fun c ->
                     Compiled.here ();
                     over c.n { law = (fun set -> elementwise set c) });
                 prop ~count:20 ~examples:forms "sums over cut and whole axes"
                   cases (fun c ->
                     Compiled.here ();
                     over c.n { law = (fun set -> folds set c) });
                 prop ~count:20 ~examples:matrices "a matrix product"
                   matrix_cases (fun c ->
                     Compiled.here ();
                     over c.n { law = (fun set -> matmul set c) });
                 prop ~count:20 ~examples:forms
                   "a vector broadcast to a cut batch" cases (fun c ->
                     Compiled.here ();
                     over c.n { law = (fun set -> biased set c) });
               ];
             group "gathers give eager's bits"
               [
                 test "over two devices" (fun () ->
                     Compiled.here ();
                     over 2 { law = gather_kinds });
                 test "over four and their mesh" (fun () ->
                     Compiled.here ();
                     over 4 { law = gather_kinds });
                 test "a window of a gathered value reads its own pieces"
                   (fun () ->
                     Compiled.here ();
                     over 2 { law = own_window };
                     over 4 { law = own_window });
               ];
             group "moves"
               [
                 test
                   "positions repeated along an axis move one element along it"
                   (fun () ->
                     Compiled.here ();
                     over 2 { law = moves });
                 test "a whole value placed onto a mesh gives eager's bits"
                   (fun () ->
                     Compiled.here ();
                     over 4 { law = onto_mesh });
               ];
             group "a batch of one"
               [
                 prop "computes where a batch of two does, compiled as eagerly"
                   batched_cases (fun c ->
                     Compiled.here ();
                     over 2 { law = (fun set -> batch_of_one set c) };
                     over 4 { law = (fun set -> batch_of_one set c) });
               ];
             group "each device runs its own kernels"
               [
                 test "over two devices" (fun () ->
                     Compiled.here ();
                     over 2 { law = (fun s -> kernels s 2 4) });
                 test "over four, one window empty" (fun () ->
                     Compiled.here ();
                     over 4 { law = (fun s -> kernels s 4 3) });
               ];
             group "programs"
               [
                 test "a data-parallel step's programs do not grow over 2 to 16"
                   (fun () ->
                     Compiled.here ();
                     flat "programs" (List.map programs [ 2; 4; 8; 16 ]));
                 test
                   "devices reading pieces of a host value at two phases run \
                    one program" (fun () ->
                     Compiled.here ();
                     List.iter
                       (fun (dt, rows, width) -> phased dt rows width)
                       phases);
                 test "nor over 3, 5 and 6, every cut even" (fun () ->
                     Compiled.here ();
                     let ns = [ 2; 3; 4; 5; 6; 8 ] in
                     flat ~ns "programs"
                       (List.map (programs ~inner:120 ~hidden:120) ns));
               ];
             group "loops"
               [
                 prop ~count:30 ~examples:loop_forms
                   "a scan over a cut carry, bit for bit" loop_cases (fun c ->
                     Compiled.here ();
                     over c.ln { law = (fun set -> scanned set c) });
                 prop ~count:20 ~examples:loop_forms
                   "an iterate stopped by a fold over a cut axis" loop_cases
                   (fun c ->
                     Compiled.here ();
                     over c.ln { law = (fun set -> iterated set c) });
                 prop ~count:15 ~examples:made_forms
                   "a scan's first value and outputs made in the program"
                   made_cases (fun c ->
                     Compiled.here ();
                     over c.mn { law = (fun set -> scan_made set c) });
                 prop ~count:15 ~examples:made_forms
                   "an iterate's first value made in the program" made_cases
                   (fun c ->
                     Compiled.here ();
                     over c.mn { law = (fun set -> iterate_made set c) });
                 test "a scan over rows made in the program" (fun () ->
                     Compiled.here ();
                     over 2 { law = rows_made };
                     over 3 { law = rows_made });
                 test "a scan's constant outputs stay on their devices"
                   (fun () ->
                     Compiled.here ();
                     over 2 { law = made_local };
                     over 3 { law = made_local });
                 test "a scan cut alike copies nothing between devices"
                   (fun () ->
                     Compiled.here ();
                     over 3 { law = local_scan });
                 test "an iterate reads its stop on the program's device"
                   (fun () ->
                     Compiled.here ();
                     over 2 { law = stop_home });
                 test "a scan over a batch of one cut across devices" (fun () ->
                     Compiled.here ();
                     over 2 { law = scan_batch_of_one };
                     over 4 { law = scan_batch_of_one });
               ];
             group "other sets"
               [
                 test "the other set holds nothing between calls" (fun () ->
                     Compiled.here ();
                     over 2 { law = held });
                 prop ~count:20 ~examples:elsewhere_forms
                   "a value placed onto another set and back compiles"
                   elsewhere_cases (fun c ->
                     Compiled.here ();
                     over c.n { law = (fun set -> elsewhere set c) });
                 prop ~count:20 ~examples:closing_forms
                   "a partial placed onto another set closes there"
                   closing_cases (fun (n, k, seed) ->
                     Compiled.here ();
                     over n { law = (fun set -> closing set n k seed) });
                 test "a detour through a set without kernels" bare_detour;
                 test "a device in both sets holds its piece" shared_device;
                 test "a detour inside a scan's step" (fun () ->
                     Compiled.here ();
                     over 3 { law = scan_detour });
               ];
             group "replicas"
               [
                 test "a result shorter than the devices" (fun () ->
                     Compiled.here ();
                     over 4 { law = (fun s -> replicas s 3) });
                 test "a share on each device, uneven" (fun () ->
                     Compiled.here ();
                     over 4 { law = (fun s -> replicas s 9) });
                 test "a share on each of three devices" (fun () ->
                     Compiled.here ();
                     over 3 { law = (fun s -> replicas s 6) });
               ];
             group "maps over a cut axis"
               [
                 prop ~count:60 ~examples:mapped_forms
                   "lanes, lane_index and a sum over the lanes" mapped (fun c ->
                     Compiled.here ();
                     over c.devices { law = (fun set -> shard_map set c) });
                 test "the lanes' indices lie where their rows lie" (fun () ->
                     Compiled.here ();
                     over 4 { law = indices });
                 test "stacked partials stay on their devices, then close"
                   (fun () ->
                     Compiled.here ();
                     over 4 { law = partials });
                 test "per-device code's programs do not grow over 2 to 16"
                   (fun () ->
                     Compiled.here ();
                     let counts = List.map mapped_programs [ 2; 4; 8; 16 ] in
                     flat "per-device" (List.map fst counts);
                     flat "accumulated" (List.map snd counts));
               ];
             group "coordinates"
               [
                 prop ~count:30 ~examples:forms
                   "functions of coordinates over cut values give eager's bits"
                   cases (fun c ->
                     Compiled.here ();
                     over c.n { law = (fun set -> coordinates set c) });
                 test "a step that reads its coordinates gives eager's bits"
                   (fun () ->
                     Compiled.here ();
                     over 3 { law = coordinate_scan });
                 test "loops of no loads, split along either axis" (fun () ->
                     Compiled.here ();
                     over 3
                       {
                         law =
                           (fun set ->
                             unloaded set (Split 0);
                             unloaded set (Split 1));
                       });
                 test "loops of no loads over a mesh" (fun () ->
                     Compiled.here ();
                     over 4 { law = (fun set -> unloaded set (Mesh (0, 1))) });
               ];
             group "partials"
               [
                 test
                   "a fold, scan, gather or scatter over a cut axis gives \
                    eager's bits in programs that do not grow" (fun () ->
                     Compiled.here ();
                     let counts = List.map partial_programs [ 2; 4; 8 ] in
                     List.iter
                       (fun (name, _) ->
                         flat ~ns:[ 2; 4; 8 ] name
                           (List.map (List.assoc name) counts))
                       (List.hd counts));
               ];
           ];
         group "searches give eager's bits"
           [
             test "a value whole on one software device" (fun () ->
                 Compiled.here ();
                 over 2 { law = (fun s -> searched s (Device 0)) });
             test "a value cut across two" (fun () ->
                 Compiled.here ();
                 over 2 { law = (fun s -> searched s (Split 0)) });
           ];
         group "dead values"
           [
             test "a dead constant it returns raises, named" dead_constant;
             test "a constant is read at the trace and kept" kept_constant;
             test "a constant donated after a call is the one it read"
               kept_after_call;
           ];
         group "checks"
           [
             prop ~count:25 ~examples:check_examples
               "a check fails as eagerly, wherever flags and data lie"
               check_cases (fun c ->
                 Compiled.here ();
                 over c.cn { law = (fun set -> checked_case set c) });
             test "two checks in order, the first made fails" (fun () ->
                 Compiled.here ();
                 over 2 { law = two_checks });
             test "a check inside a remat or a custom rule fails as eagerly"
               (fun () ->
                 Compiled.here ();
                 over 2 { law = nested_check });
             test "a passing check moves partials and one element" (fun () ->
                 Compiled.here ();
                 over 2 { law = check_moves };
                 over 3 { law = check_moves });
           ];
         group "numerics"
           [
             prop ~count:10 ~examples:quant_examples
               "a quantised product at every format and input dtype" quant_cases
               quant_product;
             prop ~count:10 ~examples:expert_examples
               "an expert product cut along its inputs" experts_cases (fun c ->
                 Compiled.here ();
                 over c.devices { law = (fun set -> expert_product set c) });
             test "a product of fewer matrices than devices keeps its sum"
               (fun () ->
                 Compiled.here ();
                 over 3 { law = few_matrices };
                 over 4 { law = few_matrices });
             group "values computed from constants"
               [
                 test "decoded bytes over two devices" (fun () ->
                     Compiled.here ();
                     decodes 2);
                 test "decoded bytes over four" (fun () ->
                     Compiled.here ();
                     decodes 4);
                 test "a table of exp2 or sin over two and four devices"
                   (fun () ->
                     Compiled.here ();
                     List.iter
                       (fun n ->
                         List.iter
                           (fun whole ->
                             over n { law = (fun s -> table s ~whole) })
                           [ true; false ])
                       [ 2; 4 ]);
                 test "Q4_K and Q6_K by a vector over two and four devices"
                   (fun () ->
                     Compiled.here ();
                     List.iter
                       (fun n ->
                         List.iter
                           (fun (q6, whole) ->
                             over n
                               { law = (fun s -> quant_vector s ~q6 ~whole) })
                           [
                             (false, true);
                             (false, false);
                             (true, true);
                             (true, false);
                           ])
                       [ 2; 4 ]);
                 test "Q4_K experts by their rows over two and four devices"
                   (fun () ->
                     Compiled.here ();
                     List.iter
                       (fun n ->
                         List.iter
                           (fun (few, whole) ->
                             over n
                               { law = (fun s -> quant_routed s ~few ~whole) })
                           [
                             (true, true);
                             (true, false);
                             (false, true);
                             (false, false);
                           ])
                       [ 2; 4 ]);
               ];
             test
               "eigenvalues and singular values of matrices that stop apart \
                hold their bounds" (fun () ->
                 Compiled.here ();
                 over 2 { law = eigh_batch };
                 over 3 { law = eigh_batch });
             group "written positions give eager's bits"
               [
                 prop ~count:30
                   ~examples:(written_forms ~cuts:[ On ])
                   "on the host"
                   (written_cases (written_forms ~cuts:[ On ]))
                   (written host);
                 prop ~count:30
                   ~examples:(written_forms ~cuts:[ On; Split 0; Split 1 ])
                   "over two devices"
                   (written_cases
                      (written_forms ~cuts:[ On; Split 0; Split 1 ]))
                   (fun c ->
                     Compiled.here ();
                     over 2 { law = (fun set -> written set c) });
               ];
             group "keys"
               [
                 prop ~count:8 "a key's placement in a program, and draws there"
                   Gen.int (fun seed ->
                     Compiled.here ();
                     over 2 { law = (fun s -> key_placement seed s) });
               ];
           ];
         group "derivatives"
           [
             group
               "a gradient under jit lies where eager's does, within its error"
               [
                 test "over two devices" (fun () ->
                     Compiled.here ();
                     over 2 { law = (fun s -> grads s 6) });
                 test "over three, uneven" (fun () ->
                     Compiled.here ();
                     over 3 { law = (fun s -> grads s 7) });
                 test "over four, one window empty" (fun () ->
                     Compiled.here ();
                     over 4 { law = (fun s -> grads s 3) });
               ];
             group "an expert product's gradient in its input"
               [
                 test "its weight cut along n over two devices" (fun () ->
                     Compiled.here ();
                     over 2 { law = expert_grad });
                 test "over three, uneven" (fun () ->
                     Compiled.here ();
                     over 3 { law = expert_grad });
               ];
             prop ~count:10 ~examples:forms
               "a call and a custom transpose inside a call run as eagerly"
               cases (fun c ->
                 Compiled.here ();
                 over c.n { law = (fun set -> calls set c) });
           ];
         group "constructs"
           [
             group "switches"
               [
                 prop ~count:20 ~examples:switch_examples
                   "a branch's value and placement, its index anywhere"
                   switch_cases (fun c ->
                     Compiled.here ();
                     over c.sn { law = (fun set -> switched set c) });
                 test "a branch not taken computes nothing" (fun () ->
                     Compiled.here ();
                     over 2 { law = untaken });
                 test "inside a scan's step and nested" (fun () ->
                     Compiled.here ();
                     over 2 { law = nested_switch };
                     over 4 { law = nested_switch });
               ];
             prop ~count:10 ~examples:forms
               "custom rules' values and derivatives are eager's bits" cases
               (fun c ->
                 Compiled.here ();
                 over c.n { law = (fun set -> customs set c) });
             prop ~count:10 ~examples:forms
               "a remat's value and gradient are eager's bits" cases (fun c ->
                 Compiled.here ();
                 over c.n { law = (fun set -> remats set c) });
             prop ~count:10 ~examples:forms
               "a root and its gradient are eager's bits" cases (fun c ->
                 Compiled.here ();
                 over c.n { law = (fun set -> states set c) });
             prop ~count:10 ~examples:forms "additions to a total" cases
               (fun c ->
                 Compiled.here ();
                 over c.n { law = (fun set -> totals set c) });
           ];
         group "emissions"
           [
             prop ~count:10 ~examples:forms
               "made at the top level, as eagerly, compiled" cases (fun c ->
                 Compiled.here ();
                 over c.n { law = (fun set -> emitted set c) });
             prop ~count:10 ~examples:emitted_forms
               "made in a scan's step, stacked, compiled" emitted_cases
               (fun c ->
                 Compiled.here ();
                 over c.ln { law = (fun set -> emitted_scan set c) });
           ];
         group "evaluated programs"
           [
             test "raises at the call on a set without kernels, named" declined;
             test "a check in a branch is evaluated, and an emission"
               declined_branches;
             test "a check of no value evaluates" (fun () ->
                 over 2 { law = no_value });
             test "a check in a loop is evaluated" (fun () ->
                 over 2 { law = in_loops });
             test "lanes cut across devices that take branches apart" (fun () ->
                 over 2 { law = lane_switch };
                 over 4 { law = lane_switch });
             test "an argument on the disk raises, named, as eagerly"
               io_argument;
             test "a capture on the disk of a cut program gives eager's values"
               io_capture;
           ];
       ])
