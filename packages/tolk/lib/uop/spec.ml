(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

type t = (unit, bool) Pattern_matcher.t

(* Rules

   A rule gives a verdict on the nodes its pattern matches: [accept] and
   [reject] whatever they are, [check] by a predicate of the node bound to
   [name], and [decide] by a function that may also decline. Construction gives
   CONST, CAST, BITCAST, PARAM, BUFFER, ALLOC and EXTERN the argument their type
   comes from, and a CONST the type of its value, so the rules check only the
   arguments construction leaves free. *)

let ops l = Op.Set.of_list l

let pat ?dtype ?src ?each ?allow_any_len ?arg ?name o =
  Upat.v ~op:(ops o) ?dtype ?src ?each ?allow_any_len ?arg ?name ()

let accept p = Pattern_matcher.rule p (fun _ -> Some true)
let reject p = Pattern_matcher.rule p (fun _ -> Some false)
let check p name f = Pattern_matcher.rule p (fun m -> Some (f (m name)))
let decide p name f = Pattern_matcher.rule p (fun m -> f (m name))

(* Nodes *)

let no_arg u = match arg u with No_arg -> true | _ -> false

(* [x] has type [dt], or is the invalid constant, which has every type. *)
let matches_dtype x dt = Dtype.equal (dtype x) dt || is_invalid (base x)

(* [dt] admits [x] when [x] has type [dt] or is weak of its kind: a weak operand
   matches only its own kind until lowering commits it. *)
let admits dt x = matches_dtype x dt || Dtype.equal (dtype x) (Dtype.weak dt)

(* A bound of a view that moves with loops: constants, loop ranges, and weak
   integer sums and products of them. *)
let rec loop_bound u =
  match op u with
  | Op.Const -> true
  | Op.Range -> is_loop_range u
  | Op.Add | Op.Mul ->
      Dtype.equal (dtype u) Dtype.Weak_int && List.for_all loop_bound (src u)
  | _ -> false

(* Storage *)

(* A define's first source is its size: a weak integer constant, or the empty
   stack of a scalar. *)
let p_size =
  Upat.any
    [
      pat [ Op.Const ] ~dtype:[ Dtype.Weak_int ] ~src:[];
      pat [ Op.Stack ] ~src:[];
    ]

(* Storage on one device has one source, its size. *)
let size_only u = List.compare_length_with (src u) 1 = 0

(* What a load or store goes through: an index or a shrink, perhaps cast. *)
let p_memory = Upat.or_casted (pat [ Op.Index; Op.Shrink ] ~name:"uidx")

let p_call =
  pat [ Op.Call ]
    ~src:[ Upat.v ~op:opaque_call_bodies () ]
    ~allow_any_len:true ~name:"x"

(* Whether [cond] is a flag at each lane of a loop of lanes: one element of a
   view of storage, at weak ranges. *)
let is_lanes_flag cond =
  let weak r = Axis_type.equal (axis_type r) Axis_type.Weak in
  (* A view of storage: movements, bitcasts and states of it. *)
  let rec views u =
    Op.Set.mem (op u) Op.Set.defines
    || (is_movement u || op u = Op.Bitcast || op u = Op.After)
       && views (nth u 0)
  in
  let lanes = Nodes.to_list (ranges cond) in
  lanes <> [] && max_numel cond = 1 && List.for_all weak lanes && views cond

(* The slots of the call [c] whose argument starts elsewhere than its parameter
   in the body takes it to, each with the start the parameter assumes, which its
   vector accesses were merged for, and what is known of the argument's, which
   does not imply it. [starts] is the body's {!param_starts}. *)
let off_starts starts c =
  let args = Array.of_list (src_without_body c) in
  let off_start (slot, param) =
    if slot < 0 || slot >= Array.length args then None
    else
      let start = storage_phase args.(slot) in
      if fits_start ~param start then None else Some (slot, param, start)
  in
  List.filter_map off_start starts

(* Bounds *)

(* Without an SMT solver, the bounds of the index are the proof: an access they
   do not prove fails, as the solver's unknown verdict does. An index reads one
   element and a shrink a run of its size, so the index, or the shrink's start,
   must lie below the number of starts whose run fits in the storage. *)
let in_bounds ~gate uidx buf idx ~run =
  let starts = Dtype.Value.(of_int (max_numel buf) - run) in
  Dtype.Value.(of_int 0 <= vmin idx && vmax idx < starts)
  || begin
    Format.printf
      "# %s NOT PROVEN IN BOUNDS: [%a, %a] is not within 0 - %a, and the bound \
       cannot be proven without a solver@.idx=%s@.mask=%s@."
      (Op.name (op uidx))
      Dtype.pp_const (vmin idx) Dtype.pp_const (vmax idx) Dtype.pp_const starts
      (Render.render ~simplify:false idx)
      (Render.render ~simplify:false gate);
    false
  end

let validate_index ?(gate = bool true) uidx =
  (not (Setting.value Setting.check_oob))
  ||
  match (op uidx, src uidx) with
  | _, _ :: idx :: _ when is_invalid idx -> true
  | Op.Index, [ buf; idx ] ->
      in_bounds ~gate uidx buf idx ~run:(Dtype.Value.of_int 0)
  | Op.Shrink, [ buf; start; len ] ->
      in_bounds ~gate uidx buf start ~run:Dtype.Value.(vmax len - of_int 1)
  | _ -> true

(* Verifying *)

(* The failure message writes the node's own argument as text, with names and
   float values bare, and its sources' arguments as literals. *)
let pp_arg_text ppf = function
  | String s | Device s -> Format.pp_print_string ppf s
  | Const c -> Dtype.pp_const ppf c
  | a -> pp_arg ppf a

let pp_src ppf x =
  Format.fprintf ppf "(%a, %a, %a)" Op.pp (op x) Dtype.pp (dtype x) pp_arg
    (arg x)

let type_verify ~calls spec ast =
  let lst = toposort ~calls ast in
  List.iteri
    (fun i u ->
      if Pattern_matcher.rewrite spec () u <> Some true then begin
        if Setting.value Setting.debug >= 3 then print_endline (Uir.render ast);
        invalid_arg
          (Format.asprintf "UOp verification failed at %d on %a %a %d [%a] %a" i
             Op.pp (op u) Dtype.pp (dtype u)
             (List.length (src u))
             (Format.pp_print_list
                ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
                pp_src)
             (src u) pp_arg_text (arg u))
      end)
    lst

let verify_starts calls =
  let read = Tbl.create 16 in
  let starts b =
    match Tbl.find_opt read b with
    | Some starts -> starts
    | None ->
        let starts = param_starts b in
        Tbl.replace read b starts;
        starts
  in
  let verify c =
    match off_starts (starts (body c)) c with
    | [] -> ()
    | (slot, param, start) :: _ ->
        let name = match arg (body c) with Kernel k -> k.name | _ -> "" in
        invalid_arg
          (Format.asprintf
             "a call of the kernel %s takes its argument %d, which starts %a, \
              where its parameter assumes a start %a"
             name slot pp_start start pp_start param)
  in
  List.iter verify calls

(* Specifications *)

(* An end or a reduction lists the ranges it closes, each once. *)
let closes_ranges x =
  let closed = List.tl (src x) in
  List.for_all (fun r -> op r = Op.Range) closed
  && List.compare_lengths (dedup_nodes closed) closed = 0

(* Whether [u] is the invalid value or a gated place, [where gate i invalid],
   itself or ordered after effects. *)
let rec is_gated u =
  match (op u, src u) with
  | Op.Where, [ _; _; alt ] -> is_invalid (base alt)
  | Op.After, x :: _ -> is_gated x
  | _ -> is_invalid (base u)

(* Whether [u] computes with a gated place, where an access takes one, and one
   can be ordered after effects or gated again. *)
let computes_gated u =
  match op u with
  | Op.Index | Op.Shrink | Op.After -> false
  | Op.Where when is_gated u -> is_gated (nth u 0)
  | _ -> List.exists is_gated (src u)

let shared : t =
  Pattern_matcher.fold (fun () ->
      [
        accept (pat [ Op.Sink ] ~dtype:[ Dtype.Void ]);
        accept (pat [ Op.Noop ]);
        accept (pat [ Op.Const ] ~src:[]);
        check (pat [ Op.Stack ] ~name:"s") "s" (fun s ->
            Helpers.all_same equal_shape (List.map shape (src s))
            && List.for_all (admits (dtype s)) (src s));
        check
          (pat [ Op.Where ] ~name:"w"
             ~src:[ Upat.v ~dtype:[ Dtype.Bool ] (); Upat.wild; Upat.wild ])
          "w"
          (fun w -> List.for_all (admits (dtype w)) (List.tl (src w)));
        Pattern_matcher.rule
          (Upat.v ~op:Op.Set.comparison ~dtype:[ Dtype.Bool ]
             ~src:[ Upat.var "x"; Upat.var "y" ]
             ())
          (fun m ->
            let x = m "x" and y = m "y" in
            Some (admits (dtype y) x || admits (dtype x) y));
        decide
          (pat [ Op.And; Op.Or; Op.Xor; Op.Shl; Op.Shr ] ~name:"x")
          "x"
          (fun x ->
            if List.exists (fun s -> Dtype.is_float (dtype s)) (src x) then
              Some false
            else None);
        Pattern_matcher.rule
          (pat [ Op.Shl; Op.Shr ] ~src:[ Upat.var "x"; Upat.var "c" ] ~name:"a")
          (fun m ->
            let a = m "a" and x = m "x" and c = m "c" in
            Some
              (matches_dtype c (dtype a)
              || Dtype.mem (dtype c) Dtype.[ Uint32; Weak_int ]
              || is_invalid (base x)));
        decide
          (pat [ Op.Truncdiv; Op.Truncmod; Op.Div; Op.Mod ] ~name:"x")
          "x"
          (fun x ->
            if
              Dtype.is_int (dtype x)
              || List.exists (fun s -> is_invalid (base s)) (src x)
            then None
            else Some false);
        check (Upat.v ~op:Op.Set.alu ~name:"x" ()) "x" (fun x ->
            List.for_all (admits (dtype x)) (src x));
        accept (pat [ Op.Bitcast; Op.Cast ] ~src:[ Upat.wild ]);
        (* A range's one source is its bound: an ordering dependency wraps the
           bound in an after. *)
        check (pat [ Op.Range ] ~src:[ Upat.wild ] ~name:"rng") "rng"
          (fun rng ->
            match arg rng with
            | Range { axis_id; _ } -> axis_id <> []
            | _ -> false);
        decide (pat [ Op.Index ] ~name:"x") "x" (fun x ->
            match src x with
            | _ :: idxs
              when List.for_all
                     (fun y -> Dtype.is_int (dtype y) || is_invalid (base y))
                     idxs ->
                Some true
            | _ -> None);
        (* An end closes bounded ranges around an effect; a back edge repeats a
           bound-less loop while its scalar condition holds. *)
        check
          (pat [ Op.End ]
             ~src:[ Upat.v ~dtype:[ Dtype.Void ] () ]
             ~allow_any_len:true ~name:"x")
          "x"
          (fun x ->
            no_arg x && closes_ranges x
            && List.for_all (fun r -> Dtype.is_int (dtype r)) (List.tl (src x)));
        check
          (pat [ Op.Backedge ] ~dtype:[ Dtype.Void ] ~name:"x"
             ~src:
               [
                 Upat.wild;
                 pat [ Op.Range ] ~dtype:[ Dtype.Void ];
                 Upat.v ~dtype:[ Dtype.Bool ] ();
               ])
          "x"
          (fun x ->
            let cond = nth x 2 in
            no_arg x && shape cond = [] && not (is_invalid (base cond)));
        (* Around calls, a loop's range bounds its trips, a range of one trip
           being its value [0], and its condition is storage of one element, or,
           in a host batch's program, a value read from one, after the loop that
           walks its calls; under an end over weak ranges, the lanes, one
           element of storage those ranges index ({!Ops.end_}). *)
        check
          (pat [ Op.Backedge ] ~dtype:[ Dtype.Void ] ~name:"x"
             ~src:
               [
                 pat [ Op.Call; Op.Linear; Op.End ];
                 pat [ Op.Range; Op.Const ];
                 Upat.v ~dtype:[ Dtype.Bool ] ();
               ])
          "x"
          (fun x ->
            let r = nth x 1 in
            no_arg x
            && Dtype.is_int (dtype r)
            && (if op r = Op.Const then arg r = Const (`Int Bigint.zero)
                else is_loop_range r)
            &&
            let cond = nth x 2 in
            addrspace cond = Some Dtype.Alu
            || max_numel (buf_uop cond) = 1
            || is_lanes_flag cond);
        (* Storage states bounds that its type holds. *)
        decide
          (pat [ Op.Buffer; Op.Alloc; Op.Param ] ~allow_any_len:true ~name:"x")
          "x"
          (fun x ->
            match (param_arg_of x).vmin_vmax with
            | Some (lo, hi) when not (exact (dtype x) [ lo; hi ]) -> Some false
            | _ -> None);
        (* A parameter of a run of storage names the storage, or a state of it,
           as a second source. *)
        accept (pat [ Op.Param ] ~src:[ p_size ]);
        accept
          (pat [ Op.Param ]
             ~src:[ p_size; pat [ Op.Param; Op.Extern; Op.Alloc; Op.After ] ]);
        accept
          (pat [ Op.Refparam ]
             ~src:[ p_size; Upat.v ~dtype:[ Dtype.Uint64 ] () ]);
        check (pat [ Op.Buffer ] ~src:[ p_size ] ~name:"x") "x" (fun x ->
            List.mem (addrspace x) [ Some Dtype.Reg; Some Dtype.Local ]);
        check (pat [ Op.Binary ] ~dtype:[ Dtype.Uint8 ] ~src:[] ~name:"x") "x"
          (fun x -> match arg x with Bytes _ -> true | _ -> false);
        (* An after orders a view, storage, a stage, an index or another after
           after effects; a constant, cast or no-op among them is a range's
           bound, which orders a loop after a sibling. *)
        accept
          (pat [ Op.After ] ~allow_any_len:true
             ~src:
               [
                 Upat.v
                   ~op:
                     (Op.Set.union Op.Set.movement
                        (Op.Set.union Op.Set.defines
                           (ops
                              Op.
                                [
                                  Stage;
                                  Index;
                                  After;
                                  Bitcast;
                                  Const;
                                  Cast;
                                  Noop;
                                  Stack;
                                ])))
                   ();
               ]);
        (* An after of a scalar or a computed value orders it after effects: a
           range's computed bound, and a staged operand's read after the next
           stage's copies through its slot, which a loop of two trips makes its
           range. *)
        check
          (pat [ Op.After ] ~allow_any_len:true ~src:[ Upat.var "x" ])
          "x"
          (fun x ->
            (shape_opt x = Some [] || addrspace x = Some Dtype.Alu)
            && not (Dtype.equal (dtype x) Dtype.Void));
        (* Native code's one source, if any, states the type and shape it
           returns. *)
        check (pat [ Op.Native ] ~allow_any_len:true ~name:"x") "x" (fun x ->
            (match arg x with Native _ -> true | _ -> false)
            && List.compare_length_with (src x) 1 <= 0);
        check p_call "x" (fun x ->
            match arg x with
            | Call _ -> off_starts (param_starts (body x)) x = []
            | _ -> false);
        accept (pat [ Op.Barrier ] ~dtype:[ Dtype.Void ]);
        Pattern_matcher.rule
          (pat [ Op.Store ]
             ~src:[ Upat.var "t"; Upat.var "v" ]
             ~allow_any_len:true)
          (fun m -> if admits (dtype (m "t")) (m "v") then None else Some false);
        (* Loads and stores through memory, a gate on the load or store; a gated
           load's alternative has the load's type. *)
        check (Upat.load p_memory []) "uidx" validate_index;
        Pattern_matcher.rule
          (Upat.load ~name:"load" p_memory
             [ Upat.var "alt"; Upat.var ~dtype:[ Dtype.Bool ] "gate" ])
          (fun m ->
            Some
              (matches_dtype (m "alt") (dtype (m "load"))
              && validate_index ~gate:(m "gate") (m "uidx")));
        check (Upat.store p_memory [ Upat.wild ]) "uidx" validate_index;
        Pattern_matcher.rule
          (Upat.store p_memory
             [ Upat.wild; Upat.var ~dtype:[ Dtype.Bool ] "gate" ])
          (fun m -> Some (validate_index ~gate:(m "gate") (m "uidx")));
        (* Any other store writes into storage or a stage, which becomes
           storage. *)
        decide
          (pat [ Op.Store ] ~dtype:[ Dtype.Void ]
             ~src:[ Upat.var "x"; Upat.wild ])
          "x"
          (fun x ->
            let b = storage_base x in
            if op b = Op.Stage || Op.Set.mem (op b) Op.Set.defines then
              Some true
            else if op b = Op.Index then None
            else Some false);
        check
          (pat [ Op.Wmma ] ~src:[ Upat.wild; Upat.wild; Upat.wild ] ~name:"x")
          "x"
          (fun x -> match arg x with Wmma _ -> true | _ -> false);
      ])

let tensor : t =
  Pattern_matcher.append
    (Pattern_matcher.fold (fun () ->
         [
           (* Scheduling decides what a call's argument becomes: it passes one
              that starts where its parameter assumes, stores another whole, or
              refuses it (Rangeify.get_kernel_graph). The kernel graph's calls
              fit their parameters. *)
           check p_call "x" (fun x ->
               match arg x with Call _ -> true | _ -> false);
           check
             (pat
                [ Op.Sin; Op.Log2; Op.Exp2; Op.Sqrt; Op.Recip ]
                ~src:[ Upat.wild ] ~name:"u")
             "u"
             (fun u -> Dtype.is_float (dtype u) || is_invalid (base (nth u 0)));
           (* A global buffer holds storage on a device; an allocation declares
              storage without a buffer. *)
           decide
             (pat [ Op.Buffer ] ~src:[ p_size ] ~allow_any_len:true ~name:"buf")
             "buf" (fun buf ->
               if addrspace buf = Some Dtype.Global then
                 Some (Option.is_some (param_arg_of buf).device && size_only buf)
               else None);
           check
             (pat [ Op.Alloc ] ~src:[ p_size ] ~allow_any_len:true ~name:"buf")
             "buf" (fun buf ->
               let p = param_arg_of buf in
               List.mem (addrspace buf)
                 Dtype.[ Some Global; Some Local; Some Reg ]
               && (Option.is_none p.device
                  || addrspace buf = Some Dtype.Global
                     && Option.is_some p.device)
               && size_only buf);
           (* Storage or a variable from outside a function, which its caller
              binds: no value is bound to it here. *)
           check
             (pat [ Op.Extern ] ~src:[ p_size ] ~allow_any_len:true ~name:"x")
             "x" (fun x ->
               let p = param_arg_of x in
               Option.is_none p.bound && size_only x
               &&
               match addrspace x with
               | Some Dtype.Global -> Option.is_some p.device
               | a -> a = Some Dtype.Alu && Option.is_none p.device);
           (* A variable has no device. *)
           decide
             (pat [ Op.Param ] ~src:[ pat [ Op.Stack ] ~src:[] ] ~name:"buf")
             "buf"
             (fun buf ->
               if is_variable buf then
                 Some (Option.is_none (param_arg_of buf).device)
               else None);
           check
             (pat [ Op.Special ]
                ~src:[ Upat.v ~dtype:[ Dtype.Weak_int ] () ]
                ~name:"s")
             "s"
             (fun s -> match arg s with String _ -> true | _ -> false);
           accept
             (pat [ Op.Reshape; Op.Expand ]
                ~src:
                  [
                    Upat.wild;
                    Upat.v
                      ~dtype:(Dtype.Weak_int :: Dtype.Void :: Dtype.ints)
                      ();
                  ]);
           check
             (pat [ Op.Pad; Op.Shrink ]
                ~src:[ Upat.wild; Upat.wild; Upat.wild ]
                ~name:"x")
             "x"
             (fun x -> equal_shape (shape (nth x 1)) (shape (nth x 2)));
           check
             (pat [ Op.Permute ] ~name:"mv"
                ~src:
                  [
                    Upat.wild;
                    Upat.op Op.Stack
                      ~each:(Upat.op ~dtype:[ Dtype.Weak_int ] Op.Const);
                  ])
             "mv"
             (fun mv ->
               let axis = function Int i -> i | Sym _ -> -1 in
               let axes = List.map axis (as_shape (nth mv 1)) in
               let n = List.length axes in
               n >= 2 && List.sort Int.compare axes = List.init n Fun.id);
           (* A reduction is over loops, never over a parameter. *)
           check
             (pat [ Op.Reduce ] ~src:[ Upat.wild ] ~allow_any_len:true ~name:"x")
             "x" (fun x ->
               match arg x with
               | Reduce { op = reduce; _ } ->
                   Op.Set.mem reduce Op.Set.reduce
                   && closes_ranges x
                   && List.for_all
                        (fun r -> Dtype.mem (dtype r) Dtype.[ Weak_int; Int32 ])
                        (List.tl (src x))
               | _ -> false);
           check
             (pat [ Op.Copy ] ~name:"copy" ~src:[ Upat.wild ]
                ~allow_any_len:true) "copy" (fun copy ->
               match arg copy with
               | Device d ->
                   (not (Helpers.is_disk_device d))
                   && List.compare_length_with (src copy) 1 = 0
               | _ -> false);
           accept (pat [ Op.Stage ] ~src:[ Upat.wild ] ~allow_any_len:true);
           (* A program holds its sink, then as compilation fills it in its
              linear form, its source and its binary. *)
           accept (pat [ Op.Linear ] ~dtype:[ Dtype.Void ]);
           accept (pat [ Op.Source ] ~dtype:[ Dtype.Void ] ~src:[]);
           accept
             (pat [ Op.Program ] ~dtype:[ Dtype.Void ] ~src:[ pat [ Op.Sink ] ]);
           accept
             (pat [ Op.Program ] ~dtype:[ Dtype.Void ]
                ~src:[ pat [ Op.Sink ]; pat [ Op.Linear ] ]);
           accept
             (pat [ Op.Program ] ~dtype:[ Dtype.Void ]
                ~src:[ pat [ Op.Sink ]; pat [ Op.Linear ]; pat [ Op.Source ] ]);
           accept
             (pat [ Op.Program ] ~dtype:[ Dtype.Void ]
                ~src:
                  [
                    pat [ Op.Sink ];
                    pat [ Op.Linear ];
                    pat [ Op.Source ];
                    pat [ Op.Binary ];
                  ]);
         ]))
    shared

(* What a kernel states of its accesses from their lowering to its program. *)
let lowered_accesses : t =
  let refuse ops broken =
    decide (Upat.v ~op:ops ~name:"x" ()) "x" (fun x ->
        if broken x then Some false else None)
  in
  let reads_storage = List.exists in_storage in
  let computing =
    Op.Set.(
      diff (union elementwise (ops [ Op.Stack; Op.Wmma ])) (ops [ Op.Bitcast ]))
  in
  Pattern_matcher.fold (fun () ->
      [
        refuse computing (fun x -> reads_storage (src x));
        refuse
          (ops [ Op.Index; Op.Store ])
          (fun x -> reads_storage (List.tl (src x)));
        refuse (ops [ Op.Index ]) (fun x ->
            match src x with [ _; i ] -> shape_opt i <> Some [] | _ -> true);
        (* A boolean is a byte that is not 0, and its storage can hold any byte,
           so a kernel holds boolean storage as bytes. *)
        refuse Op.Set.all (fun x -> Dtype.is_bool (dtype x) && in_storage x);
        refuse Op.Set.all computes_gated;
      ])

let accesses : t = Pattern_matcher.append lowered_accesses tensor

let program : t =
  Pattern_matcher.append
    (Pattern_matcher.fold (fun () ->
         [
           (* A program's parameters name no device: its call's arguments do. *)
           decide (pat [ Op.Param ] ~name:"x") "x" (fun x ->
               if Option.is_some (param_arg_of x).device then Some false
               else None);
           (* A bare constant appears only under the cast stating its width, or
              as a define's size. *)
           decide
             (Upat.v ~op:(Op.Set.diff Op.Set.all Op.Set.defines) ~name:"x" ())
             "x"
             (fun x ->
               if
                 op x <> Op.Cast
                 && List.exists (fun s -> op s = Op.Const) (src x)
               then Some false
               else None);
           reject
             (Upat.v
                ~op:(Op.Set.diff Op.Set.all (ops [ Op.Const ]))
                ~dtype:Dtype.weaks ());
           (* The one movement is a shrink of storage by a constant length. *)
           accept
             (pat [ Op.Shrink ]
                ~src:
                  [
                    Upat.or_bitcasted
                      (Upat.v
                         ~op:(Op.Set.union Op.Set.defines (ops [ Op.After ]))
                         ());
                    Upat.wild;
                    Upat.or_casted (pat [ Op.Const ]);
                  ]);
           reject (Upat.v ~op:Op.Set.movement ());
           reject (Upat.const `Invalid);
           accept
             (pat [ Op.If ] ~dtype:[ Dtype.Void ]
                ~src:
                  [
                    Upat.v ~dtype:[ Dtype.Bool ] ();
                    pat [ Op.Cast; Op.Index; Op.Shrink ];
                  ]);
           (* a branch, which names no place *)
           accept
             (pat [ Op.If ] ~dtype:[ Dtype.Void ]
                ~src:[ Upat.v ~dtype:[ Dtype.Bool ] () ]);
           accept
             (pat [ Op.Endif ] ~dtype:[ Dtype.Void ] ~src:[ pat [ Op.If ] ]);
           check
             (pat [ Op.Special ]
                ~src:[ Upat.v ~dtype:[ Dtype.Int32 ] () ]
                ~name:"s")
             "s"
             (fun s -> match arg s with String _ -> true | _ -> false);
           (* The linearizer orders a loop bounded by a scalar load after the
              range or loop end before it by an after of the load. It orders no
              load after an effect: one that must read after a store reads
              through an after of its buffer. *)
           check
             (pat [ Op.After ] ~allow_any_len:true
                ~src:[ Upat.v ~op:(ops [ Op.Load ]) () ]
                ~name:"a")
             "a"
             (fun a ->
               shape_opt (nth a 0) = Some []
               && List.for_all
                    (fun d -> List.mem (op d) [ Op.Range; Op.End; Op.Backedge ])
                    (List.tl (src a)));
         ]))
    (Pattern_matcher.append lowered_accesses shared)

let kernel_graph : t =
  Pattern_matcher.fold (fun () ->
      [
        accept (pat [ Op.Sink ] ~dtype:[ Dtype.Void ]);
        accept (pat [ Op.Const ] ~src:[]);
        accept (pat [ Op.Cast ] ~src:[ pat [ Op.Const ] ~src:[] ]);
        decide (pat [ Op.Stack ] ~name:"s") "s" (fun s ->
            if
              List.for_all
                (fun x -> op x = Op.Param || op x = Op.Extern || loop_bound x)
                (src s)
            then Some true
            else None);
        accept (pat [ Op.Param ] ~src:[ p_size ]);
        accept
          (pat [ Op.Param ]
             ~src:[ p_size; pat [ Op.Param; Op.Extern; Op.Alloc; Op.After ] ]);
        accept (pat [ Op.Extern ] ~src:[ p_size ] ~allow_any_len:true);
        check (pat [ Op.Buffer ] ~src:[ p_size ] ~allow_any_len:true ~name:"x")
          "x" (fun x ->
            size_only x
            && List.mem (addrspace x)
                 Dtype.[ Some Global; Some Local; Some Reg ]);
        check (pat [ Op.Alloc ] ~src:[ p_size ] ~allow_any_len:true ~name:"x")
          "x" (fun x -> size_only x && addrspace x = Some Dtype.Global);
        accept (pat [ Op.Bitcast ]);
        (* A loop range runs the calls an end closes it around. Its one source
           is its bound, which a view's bounds are made of. *)
        check (pat [ Op.Range ] ~name:"r") "r" (fun r ->
            List.compare_length_with (src r) 1 = 0
            && is_loop_range r
            && loop_bound (nth r 0));
        check (pat [ Op.End ] ~name:"e") "e" (fun e ->
            op (nth e 0) = Op.Call
            && List.for_all is_loop_range (List.tl (src e)));
        check
          (pat [ Op.Backedge ] ~name:"e"
             ~src:[ pat [ Op.Call ]; Upat.wild; Upat.wild ])
          "e"
          (fun e ->
            let r = nth e 1 in
            is_loop_range r || op r = Op.Const);
        (* A call reads a run of storage, or in a loop a view of storage that
           moves with the loop's ranges, its bounds weak integer arithmetic on
           them. *)
        check (pat [ Op.Shrink ] ~allow_any_len:true ~name:"v") "v" (fun v ->
            match Nodes.to_list (ranges v) with
            | [] -> run_of_storage v
            | rs -> List.for_all is_loop_range rs);
        check
          (pat [ Op.Add; Op.Mul ] ~dtype:[ Dtype.Weak_int ] ~name:"x")
          "x"
          (fun x -> List.for_all loop_bound (src x));
        (* Scheduling copies storage that a call reads through one argument and
           writes through another, at the start the read's parameter assumes. *)
        check p_call "x" (fun c ->
            List.for_all
              (fun (slot, _, _) -> reads_storage_written c slot)
              (off_starts (param_starts (body c)) c));
        accept
          (pat [ Op.After ] ~allow_any_len:true
             ~src:
               [
                 Upat.v
                   ~op:
                     (Op.Set.union Op.Set.movement
                        (Op.Set.union Op.Set.defines
                           (ops Op.[ After; Bitcast ])))
                   ();
               ]);
      ])
