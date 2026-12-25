(* Builders and the law that a rewrite keeps the value, shared by the suites of
   Shape's rules and of Symbolic. *)

open Windtrap
open Tolk
open Dtypes

let uop = Uops.uop

(* Builders *)

let i n = `Int (Bigint.of_int n)

let var ?dtype name lo hi = Ops.variable ?dtype name (i lo) (i hi)

(* [rewrite ~order m u] is [u] rewritten by [m], after the sources unless
   [order] is [before]. *)
let before m = Ops.Before_sources m

let rewrite ?(order = fun m -> Ops.After_sources m) m u =
  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u (order m)

let symbolic u = rewrite Shape.symbolic u
let sym u = rewrite Symbolic.sym u

(* Values

   The law that a rewrite keeps the value: at bindings of an expression's
   leaves, the rewritten expression evaluates to what the expression does, as
   the machine computes it, wrapping included, and within the bounds it
   claims. *)

(* Exact graphs *)

(* The graphs the law covers: integer and boolean arithmetic over constants and
   leaves. Floats have their own law, at IEEE's special values. *)
let exact u =
  let node n =
    (not (Dtype.is_float (Ops.dtype n)))
    &&
    match (Ops.op n, Ops.arg n) with
    | Param, Param { addrspace = Alu; vmin_vmax = Some _; _ } -> true
    | Param, _ -> false
    | (Const | Range | Special | Cast | Bitcast), _ -> true
    | op, _ -> Op.Set.mem op Op.Set.alu && op <> Op.Threefry
  in
  (* A parameter's, buffer's or allocation's first source is its size, which no
     value reads: a variable's is the empty stack. *)
  let value_src n =
    match (Ops.op n, Ops.src n) with
    | (Param | Buffer | Alloc), _ :: rest -> rest
    | _, src -> src
  in
  let seen = Ops.Tbl.create 64 in
  let rec walk n =
    Ops.Tbl.mem seen n
    || begin
      Ops.Tbl.add seen n ();
      node n && List.for_all walk (value_src n)
    end
  in
  walk u

(* Leaves *)

let is_leaf u =
  match Ops.arg u with
  | Param { bound = Some _; _ } -> false
  | _ -> Option.is_some (Interpreter.name u)

(* [draw rng k lo hi] is [lo] for the first binding, [hi] for the second, and a
   value between them after. *)
let draw rng k lo hi =
  let span = Bigint.(hi - lo) in
  match k with
  | 0 -> lo
  | 1 -> hi
  | _ when Bigint.fits_int span && Bigint.to_int span < 1 lsl 30 ->
      Bigint.add lo
        (Bigint.of_int (Random.State.int rng (Bigint.to_int span + 1)))
  | _ ->
      (match Random.State.int rng 4 with
        | 0 -> Bigint.(lo + of_int (Random.State.int rng 1000))
        | 1 -> Bigint.(hi - of_int (Random.State.int rng 1000))
        | 2 -> Bigint.(floordiv (lo + hi) (of_int 2))
        | _ -> Bigint.zero)
      |> Bigint.min hi |> Bigint.max lo

let variable_value rng k (arg : Ops.param_arg) =
  match arg.vmin_vmax with
  | Some (`Bool lo, `Bool hi) -> (
      match k with
      | 0 -> `Bool lo
      | 1 -> `Bool hi
      | _ -> `Bool (Random.State.bool rng))
  | Some (lo, hi) ->
      `Int (draw rng k (Dtype.Value.to_z lo) (Dtype.Value.to_z hi))
  | None -> invalid_arg "a variable without bounds"

(* A range and a hardware index count from 0 below their end, which the binding
   so far gives. An empty one has no value, and neither has the binding. *)
let counter_value rng k env u =
  match Interpreter.eval ~vars:env (Ops.nth u 0) with
  | `Int n when Bigint.(n > zero) ->
      Some (`Int (draw rng k Bigint.zero Bigint.(n - one)))
  | _ -> None

(* [bindings rng k us] is the [k]th binding of the leaves of [us] by name, or
   [None] if a range it binds is empty or two leaves share a name. *)
let bindings rng k us =
  let leaves = List.filter is_leaf (Ops.toposort ~calls:Enter (Ops.sink us)) in
  let names = List.filter_map Interpreter.name leaves in
  if List.length (List.sort_uniq String.compare names) <> List.length names then
    None
  else
    List.fold_left2
      (fun env u name ->
        Option.bind env (fun env ->
            match Ops.arg u with
            | Param arg -> Some ((name, variable_value rng k arg) :: env)
            | _ ->
                Option.map
                  (fun v -> (name, v) :: env)
                  (counter_value rng k env u)))
      (Some []) leaves names

(* A weak integer's division by zero is unspecified, and so is an expression
   that divides so. *)
let defined env u =
  List.for_all
    (fun n ->
      match Ops.op n with
      | (Div | Mod | Truncdiv | Truncmod) when Shape.weak n -> (
          match Interpreter.eval ~vars:env (Ops.nth n 1) with
          | `Int d -> not (Bigint.equal d Bigint.zero)
          | _ -> true)
      | _ -> true)
    (Ops.toposort ~calls:Enter u)

let pp_binding ppf env =
  let pp_one ppf (name, v) = Format.fprintf ppf "%s=%a" name Dtype.pp_const v in
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.fprintf ppf ", ")
    pp_one ppf (List.rev env)

(* The law *)

let within_bounds ~msg u v =
  match (v : Dtype.const) with
  | `Invalid | `Float _ -> ()
  | (`Int _ | `Bool _) as v ->
      let lo = Ops.vmin u and hi = Ops.vmax u in
      if not Dtype.Value.(lo <= v && v <= hi) then
        failf "%s: %a is outside the bounds [%a, %a]" msg Dtype.pp_const v
          Dtype.pp_const lo Dtype.pp_const hi

let keeps_value ?(count = 16) ?(wrapping = false) ~name before after =
  if not (exact before && exact after) then 0
  else begin
    let rng = Random.State.make [| Hashtbl.hash (name, Ops.key before) |] in
    let constants =
      not (List.exists is_leaf (Ops.toposort ~calls:Enter before))
    in
    let defined env =
      defined env before
      && (wrapping || constants || not (Interpreter.overflows ~vars:env before))
    in
    let checked = ref 0 in
    for k = 0 to count - 1 do
      match bindings rng k [ before; after ] with
      | Some env when defined env ->
          let msg = Format.asprintf "%s at %a" name pp_binding env in
          let v = Interpreter.eval ~vars:env before in
          equal ~msg const v (Interpreter.eval ~vars:env after);
          within_bounds ~msg after v;
          incr checked
      | _ -> ()
    done;
    !checked
  end

(* Floats

   The law that a rewrite keeps a float value bit for bit: at bindings of an
   expression's scalar parameters to IEEE's special values, the rewritten
   expression evaluates to what the expression does, signed zeros, infinities
   and subnormals included; any NaN is every NaN, since neither nx nor a target
   pins a computed NaN's bits. *)

let float32 x = Dtype.truncate Float32 (`Float x)

(* The mantissa bits and the least and greatest exponents of a normal float of
   [dt]. *)
let format (dt : Dtype.t) =
  match dt with
  | Float16 -> (10, -14, 15)
  | Bfloat16 -> (7, -126, 127)
  | Float32 -> (23, -126, 127)
  | Float64 -> (52, -1022, 1023)
  | _ -> invalid_arg "Simplification.specials_of: not a float type"

let specials_of dt =
  let m, emin, emax = format dt in
  let greatest = Float.ldexp (2. -. Float.ldexp 1. (-m)) emax in
  let least_subnormal = Float.ldexp 1. (emin - m) in
  let greatest_subnormal = Float.ldexp 1. emin -. least_subnormal in
  List.map
    (fun x -> Dtype.truncate dt (`Float x))
    [
      0.;
      -0.;
      Float.infinity;
      Float.neg_infinity;
      Float.nan;
      greatest;
      -.greatest;
      least_subnormal;
      -.least_subnormal;
      greatest_subnormal;
      1.;
      -1.;
      0.5;
      3.;
      1e30;
    ]

let specials = specials_of Float32

let same_float : Dtype.const Testable.t =
  let nan = function `Float x -> Float.is_nan x | _ -> false in
  Testable.make ~pp:Dtype.pp_const ~equal:(fun v0 v1 ->
      (nan v0 && nan v1) || Testable.equal Dtypes.const v0 v1)

(* [keeps_float_value ~name before after] checks that [after] has [before]'s
   value at [count] bindings of the scalar parameters of slots [0] to [2] to
   specials: the first binds each of them to each special in turn, the others at
   random. *)
let keeps_float_value ?(count = 24) ?(dtype = Dtype.Float32) ~name before after
    =
  let rng = Random.State.make [| Hashtbl.hash (name, Ops.key before) |] in
  let specials = specials_of dtype in
  let n = List.length specials in
  for k = 0 to count - 1 do
    let pick slot =
      if k < n then List.nth specials ((k + slot) mod n)
      else List.nth specials (Random.State.int rng n)
    in
    let params = List.init 3 (fun slot -> (slot, pick slot)) in
    let msg =
      Format.asprintf "%s at %a" name
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.fprintf ppf ", ")
           (fun ppf (s, v) -> Format.fprintf ppf "p%d=%a" s Dtype.pp_const v))
        params
    in
    equal ~msg same_float
      (Interpreter.eval ~params before)
      (Interpreter.eval ~params after)
  done
