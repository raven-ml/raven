(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

type t = (unit, bool) Pattern_matcher.t

(* Rules *)

let ops l = Op.Set.of_list l

let pat ?dtype ?src ?each ?allow_any_len ?arg ?name o =
  Upat.v ~op:(ops o) ?dtype ?src ?each ?allow_any_len ?arg ?name ()

let accept p = Pattern_matcher.rule p (fun _ -> Some true)
let reject p = Pattern_matcher.rule p (fun _ -> Some false)
let check p name f = Pattern_matcher.rule p (fun m -> Some (f (m name)))
let decide p name f = Pattern_matcher.rule p (fun m -> f (m name))

(* Helpers *)

(* A shrink's run lies within its source when it has the source's axes and, on
   each axis, its start is at least 0 and its start and size are at most the
   axis's size. *)
let validate_shrink ~gate s =
  let bounds = function
    | Int n -> (Dtype.Value.of_int n, Dtype.Value.of_int n)
    | Sym u -> (vmin u, vmax u)
  in
  let within (start, size) n =
    let lo, hi = bounds start and _, most = bounds size in
    let last = Dtype.Value.(hi + most) in
    Dtype.Value.(of_int 0 <= lo && last <= of_int n)
    || begin
      Format.eprintf
        "# SHRINK NOT PROVEN IN BOUNDS: [%a, %a) is not within 0 - %d, and the \
         bound cannot be proven without a solver@.mask=%s@."
        Dtype.pp_const lo Dtype.pp_const last n
        (Render.render ~simplify:false gate);
      false
    end
  in
  match marg s with
  | Shrink axes ->
      let shape = max_shape (nth s 0) in
      List.compare_lengths axes shape = 0 && List.for_all2 within axes shape
  | _ -> true

let validate_index ?(gate = bool true) uidx =
  match src uidx with
  | _ when op uidx = Op.Shrink && Setting.value Setting.check_oob ->
      validate_shrink ~gate uidx
  | [ buf; idx ]
    when (not (is_invalid idx)) && Setting.value Setting.check_oob
    ->
      (* Without an SMT solver, the bounds of the index are the proof: an index
         they do not prove fails, as the solver's unknown verdict does. *)
      let sz = max_numel buf in
      Dtype.Value.(of_int 0 <= vmin idx && vmax idx < of_int sz)
      || begin
        Format.eprintf
          "# INDEX NOT PROVEN IN BOUNDS: [%a, %a] is not within 0 - %d, and \
           the bound cannot be proven without a solver@.idx=%s@.mask=%s@."
          Dtype.pp_const (vmin idx) Dtype.pp_const (vmax idx) sz
          (Render.render ~simplify:false idx)
          (Render.render ~simplify:false gate);
        false
      end
  | _ -> true

(* The failure message writes the node's own argument as text, with names and
   float values bare, and its sources' arguments as literals. *)
let pp_arg_text ppf = function
  | String s | Device s -> Format.pp_print_string ppf s
  | Const c -> Dtype.pp_const ppf c
  | a -> pp_arg ppf a

let type_verify ~calls spec ast =
  let lst = toposort ~calls ast in
  List.iteri
    (fun i u ->
      if Pattern_matcher.rewrite spec () u <> Some true then begin
        if Setting.value Setting.debug >= 3 then
          prerr_endline (Render.render_uir lst);
        let pp_src ppf x =
          Format.fprintf ppf "(%a, %a, %a)" Op.pp (op x) Dtype.pp (dtype x)
            pp_arg (arg x)
        in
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

(* Specifications *)

let no_arg u = match arg u with No_arg -> true | _ -> false
let matches_dtype x dt = Dtype.equal (dtype x) dt || is_invalid (base x)
(* A weak operand matches only its own kind. *)
let is_weak_of dt x = Dtype.equal (dtype x) (Dtype.weak dt)
let all_same eq = function [] -> true | x :: r -> List.for_all (eq x) r
let shape_equal s0 s1 = List.equal Sint.equal s0 s1

(* Storage has one source, its size. *)
let size_only u = List.compare_length_with (src u) 1 = 0

(* Construction gives CONST, CAST, BITCAST, PARAM, BUFFER, ALLOC and EXTERN the
   argument their type comes from, and a CONST the type of its value, so the
   rules check only the arguments construction leaves free. *)

let memory = Upat.or_casted (pat [ Op.Index; Op.Shrink ] ~name:"uidx")

(* A define's first source is its size: a weak integer constant, or the empty
   stack of a scalar. *)
let p_size =
  Upat.any
    [ pat [ Op.Const ] ~dtype:[ Dtype.Weak_int ] ~src:[]; pat [ Op.Stack ] ~src:[] ]

(* Each argument of storage starts where its parameter in the body takes it to:
   what is known of the argument's start implies what the parameter assumes,
   which its vector accesses were merged for. *)
let args_fit c =
  let args = Array.of_list (src_without_body c) in
  List.for_all
    (fun u ->
      match (op u, arg u) with
      | Op.Param, Param p
        when p.addrspace = Dtype.Global
             && p.slot >= 0
             && p.slot < Array.length args ->
          fits_start ~param:(p.align, p.phase) (storage_phase args.(p.slot))
          (* Storage the call also writes is read through a copy, which
             scheduling makes at the parameter's start. *)
          || reads_storage_written c p.slot
      | _ -> true)
    (toposort ~calls:Skip (body c))

let shared : t =
  Pattern_matcher.fold
    (fun () -> [
      accept (pat [ Op.Sink ] ~dtype:[ Dtype.Void ]);
      accept (pat [ Op.Noop ]);
      accept (pat [ Op.Const ] ~src:[]);
      accept (pat [ Op.Stack ] ~dtype:[ Dtype.Void ] ~src:[]);
      check (pat [ Op.Stack ] ~src:[ Upat.wild ] ~allow_any_len:true ~name:"s")
        "s" (fun s ->
          all_same shape_equal (List.map shape (src s))
          && List.for_all
               (fun x -> matches_dtype x (dtype s) || is_weak_of (dtype s) x)
               (src s));
      check
        (pat [ Op.Where ] ~name:"w"
           ~src:[ Upat.v ~dtype:[ Dtype.Bool ] (); Upat.wild; Upat.wild ])
        "w"
        (fun w ->
          List.for_all
            (fun s -> matches_dtype s (dtype w) || is_weak_of (dtype w) s)
            (List.tl (src w)));
      Pattern_matcher.rule
        (Upat.v ~op:Op.Set.comparison ~dtype:[ Dtype.Bool ]
           ~src:[ Upat.var "x"; Upat.var "y" ]
           ())
        (fun m ->
          let x = m "x" and y = m "y" in
          Some
            (matches_dtype x (dtype y)
            || matches_dtype y (dtype x)
            || is_weak_of (dtype y) x
            || is_weak_of (dtype x) y));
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
          List.for_all
            (fun y -> matches_dtype y (dtype x) || is_weak_of (dtype x) y)
            (src x));
      accept (pat [ Op.Bitcast; Op.Cast ] ~src:[ Upat.wild ]);
      (* A range's one source is its bound: an ordering dependency wraps the
         bound in an after. *)
      check (pat [ Op.Range ] ~src:[ Upat.wild ] ~name:"rng") "rng" (fun rng ->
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
      check
        (pat [ Op.End ]
           ~src:[ Upat.v ~dtype:[ Dtype.Void ] () ]
           ~allow_any_len:true ~name:"x")
        "x"
        (fun x ->
          no_arg x
          && List.for_all
               (fun u -> op u = Op.Range && Dtype.is_int (dtype u))
               (List.tl (src x)));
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
              else Axis_type.equal (axis_type r) Axis_type.Loop)
          &&
          let cond = nth x 2 in
          let weak r = Axis_type.equal (axis_type r) Axis_type.Weak in
          (* A view of storage: movements, bitcasts and states of it. *)
          let rec views u =
            Op.Set.mem (op u) Op.Set.defines
            || (Op.Set.mem (op u) Op.Set.movement
                || op u = Op.Bitcast || op u = Op.After)
               && views (nth u 0)
          in
          let lanes = Nodes.to_list (ranges cond) in
          addrspace cond = Some Dtype.Alu
          || max_numel (buf_uop cond) = 1
          || lanes <> []
             && max_numel cond = 1
             && List.for_all weak lanes
             && views cond);
      accept (pat [ Op.Param ] ~src:[ p_size ]);
      accept (pat [ Op.Param ] ~src:[ p_size; pat [ Op.Param; Op.After ] ]);
      accept
        (pat [ Op.Refparam ]
           ~src:[ p_size; Upat.v ~dtype:[ Dtype.Uint64 ] () ]);
      check (pat [ Op.Buffer ] ~src:[ p_size ] ~name:"x") "x" (fun x ->
          List.mem (addrspace x) [ Some Dtype.Reg; Some Dtype.Local ]);
      check (pat [ Op.Binary ] ~dtype:[ Dtype.Uint8 ] ~src:[] ~name:"x") "x"
        (fun x -> match arg x with Bytes _ -> true | _ -> false);
      accept
        (pat [ Op.After ] ~allow_any_len:true
           ~src:
             [
               Upat.v
                 ~op:
                   (Op.Set.union Op.Set.movement
                      (ops
                         Op.
                           [
                             Param;
                             Buffer;
                             Alloc;
                             Stage;
                             Index;
                             After;
                             Bitcast;
                             Const;
                             Cast;
                             Noop;
                             Stack;
                           ]))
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
      check
        (pat [ Op.Call ]
           ~src:[ Upat.v ~op:opaque_call_bodies () ]
           ~allow_any_len:true ~name:"x")
        "x"
        (fun x -> match arg x with Call _ -> args_fit x | _ -> false);
      accept (pat [ Op.Barrier ] ~dtype:[ Dtype.Void ]);
      (* A store's value matches its target's dtype. *)
      decide
        (pat [ Op.Store ] ~src:[ Upat.var "t"; Upat.var "v" ]
           ~allow_any_len:true ~name:"x")
        "x"
        (fun x ->
          let t = nth x 0 and v = nth x 1 in
          if matches_dtype v (dtype t) || is_weak_of (dtype t) v then None
          else Some false);
      check (Upat.load memory []) "uidx" validate_index;
      Pattern_matcher.rule
        (Upat.load ~name:"load" memory
           [ Upat.var "alt"; Upat.var ~dtype:[ Dtype.Bool ] "gate" ])
        (fun m ->
          Some
            (matches_dtype (m "alt") (dtype (m "load"))
            && validate_index ~gate:(m "gate") (m "uidx")));
      check (Upat.store memory [ Upat.wild ]) "uidx" validate_index;
      Pattern_matcher.rule
        (Upat.store memory [ Upat.wild; Upat.var ~dtype:[ Dtype.Bool ] "gate" ])
        (fun m -> Some (validate_index ~gate:(m "gate") (m "uidx")));
      decide
        (pat [ Op.Store ] ~dtype:[ Dtype.Void ]
           ~src:[ Upat.var "x"; Upat.wild ])
        "x"
        (fun x ->
          let b = storage_base x in
          if op b = Op.Stage || Op.Set.mem (op b) Op.Set.defines then Some true
          else if op b = Op.Index then None
          else Some false);
      check
        (pat [ Op.Wmma ] ~src:[ Upat.wild; Upat.wild; Upat.wild ] ~name:"x")
        "x"
        (fun x -> match arg x with Wmma _ -> true | _ -> false);
    ])

let is_device = Option.is_some

let tensor : t =
  Pattern_matcher.append
    (Pattern_matcher.fold
       (fun () -> [
         (* Scheduling decides what a call's argument becomes: it passes one
            that starts where its parameter assumes, stores another whole, or
            refuses it (Indexing.run_rangeify). The kernel graph's calls fit
            their parameters. *)
         check
           (pat [ Op.Call ]
              ~src:[ Upat.v ~op:opaque_call_bodies () ]
              ~allow_any_len:true ~name:"x")
           "x"
           (fun x -> match arg x with Call _ -> true | _ -> false);
         check
           (pat
              [ Op.Sin; Op.Log2; Op.Exp2; Op.Sqrt; Op.Recip ]
              ~src:[ Upat.wild ] ~name:"u")
           "u"
           (fun u -> Dtype.is_float (dtype u) || is_invalid (base (nth u 0)));
         decide
           (pat [ Op.Buffer ] ~src:[ p_size ] ~allow_any_len:true ~name:"buf")
           "buf"
           (fun buf ->
             if addrspace buf = Some Dtype.Global then
               Some (is_device (param_arg_of buf).device && size_only buf)
             else None);
         check
           (pat [ Op.Alloc ] ~src:[ p_size ] ~allow_any_len:true ~name:"buf")
           "buf"
           (fun buf ->
             let p = param_arg_of buf in
             List.mem (addrspace buf)
               Dtype.[ Some Global; Some Local; Some Reg ]
             && (Option.is_none p.device
                || (addrspace buf = Some Dtype.Global && is_device p.device))
             && size_only buf);
         (* Storage or a variable from outside a function, which its caller
            binds: no value is bound to it here. *)
         check
           (pat [ Op.Extern ] ~src:[ p_size ] ~allow_any_len:true ~name:"x")
           "x"
           (fun x ->
             let p = param_arg_of x in
             Option.is_none p.bound
             &&
             match addrspace x with
             | Some Dtype.Global -> is_device p.device
             | a -> a = Some Dtype.Alu && Option.is_none p.device);
         decide
           (pat [ Op.Param ] ~src:[ pat [ Op.Stack ] ~src:[] ] ~name:"buf")
           "buf"
           (fun buf ->
             if is_variable buf then Some (Option.is_none (param_arg_of buf).device)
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
                  Upat.v ~dtype:(Dtype.Weak_int :: Dtype.Void :: Dtype.ints) ();
                ]);
         check
           (pat [ Op.Pad; Op.Shrink ]
              ~src:[ Upat.wild; Upat.wild; Upat.wild ]
              ~name:"x")
           "x"
           (fun x -> shape_equal (shape (nth x 1)) (shape (nth x 2)));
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
         check
           (pat [ Op.Reduce ] ~src:[ Upat.wild ] ~allow_any_len:true ~name:"x")
           "x" (fun x ->
             match arg x with
             | Reduce { op; _ } ->
                 Op.Set.mem op Op.Set.reduce
                 && List.for_all
                      (fun y -> Dtype.mem (dtype y) Dtype.[ Weak_int; Int32 ])
                      (List.tl (src x))
             | _ -> false);
         check
           (pat [ Op.Copy ] ~name:"copy" ~src:[ Upat.wild ] ~allow_any_len:true)
           "copy" (fun copy ->
             match arg copy with
             | Device d ->
                 (not (Helpers.is_disk_device d))
                 && List.compare_length_with (src copy) 1 = 0
             | _ -> false);
         accept
           (pat
              [ Op.Detach; Op.Contiguous_backward ]
              ~src:[ Upat.wild ] ~arg:No_arg);
         accept (pat [ Op.Stage ] ~src:[ Upat.wild ] ~allow_any_len:true);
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

(* The rules of programs. *)
let program : t =
  Pattern_matcher.append
    (Pattern_matcher.fold
       (fun () -> [
         (* A program's parameters name no device: its call's arguments do. *)
         decide (pat [ Op.Param ] ~name:"x") "x" (fun x ->
             if Option.is_some (param_arg_of x).device then Some false else None);
         (* A bare constant appears only under the cast stating its width, or
            as a define's size. *)
         decide
           (Upat.v ~op:(Op.Set.diff Op.Set.all Op.Set.defines) ~name:"x" ())
           "x"
           (fun x ->
             if
               op x <> Op.Cast && List.exists (fun s -> op s = Op.Const) (src x)
             then Some false
             else None);
         reject
           (Upat.v
              ~op:(Op.Set.diff Op.Set.all (ops [ Op.Const ]))
              ~dtype:Dtype.weaks ());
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
         check
           (pat [ Op.Buffer; Op.Alloc ] ~src:[ p_size ] ~name:"x")
           "x"
           (fun x -> List.mem (addrspace x) Dtype.[ Some Reg; Some Local ]);
         reject (Upat.const `Invalid);
         accept
           (pat [ Op.If ] ~dtype:[ Dtype.Void ]
              ~src:
                [
                  Upat.v ~dtype:[ Dtype.Bool ] ();
                  pat [ Op.Cast; Op.Index; Op.Shrink ];
                ]);
         accept (pat [ Op.Endif ] ~dtype:[ Dtype.Void ] ~src:[ pat [ Op.If ] ]);
         check
           (pat [ Op.Special ]
              ~src:[ Upat.v ~dtype:[ Dtype.Int32 ] () ]
              ~name:"s")
           "s"
           (fun s -> match arg s with String _ -> true | _ -> false);
         (* The linearizer orders a loop bounded by a scalar load after the
            range or loop end before it by an after of the load. It orders no
            load after an effect: one that must read after a store reads
            through an after of its buffer. A load after loads, as a lane
            selected from loaded lanes is, needs no order. *)
         check
           (pat [ Op.After ] ~allow_any_len:true
              ~src:[ Upat.v ~op:(ops [ Op.Load ]) () ]
              ~name:"a")
           "a"
           (fun a ->
             shape_opt (nth a 0) = Some []
             && List.for_all
                  (fun d ->
                    List.mem (op d) [ Op.Range; Op.End; Op.Backedge; Op.Load ])
                  (List.tl (src a)));
       ]))
    shared

let full : t =
  Pattern_matcher.concat
    [
      Pattern_matcher.fold
        (fun () -> [
          check
            (pat [ Op.End ]
               ~src:[ Upat.v ~dtype:[ Dtype.Void ] (); Upat.wild ]
               ~allow_any_len:true ~name:"x")
            "x"
            (fun x ->
              no_arg x
              && List.for_all
                   (fun u -> Dtype.is_int (dtype u))
                   (List.tl (src x)));
          accept (pat [ Op.After ] ~src:[ Upat.wild ] ~allow_any_len:true);
          accept (pat [ Op.Load; Op.Store ]);
        ]);
      tensor;
      program;
    ]

let loop r = Axis_type.equal (axis_type r) Axis_type.Loop

(* A bound of a view that moves with loops: constants, loop ranges, and weak
   integer sums and products of them. *)
let rec loop_bound u =
  match op u with
  | Op.Const -> true
  | Op.Range -> loop u
  | Op.Add | Op.Mul ->
      Dtype.equal (dtype u) Dtype.Weak_int && List.for_all loop_bound (src u)
  | _ -> false

let kernel_graph : t =
  Pattern_matcher.fold
    (fun () -> [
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
      accept (pat [ Op.Param ] ~src:[ p_size; pat [ Op.Param; Op.After ] ]);
      accept (pat [ Op.Extern ] ~src:[ p_size ] ~allow_any_len:true);
      check (pat [ Op.Buffer ] ~src:[ p_size ] ~allow_any_len:true ~name:"x") "x"
        (fun x ->
          size_only x
          && List.mem (addrspace x) Dtype.[ Some Global; Some Local; Some Reg ]);
      check (pat [ Op.Alloc ] ~src:[ p_size ] ~allow_any_len:true ~name:"x") "x"
        (fun x -> size_only x && addrspace x = Some Dtype.Global);
      accept (pat [ Op.Bitcast ]);
      (* A loop range runs the calls an end closes it around. Its one source
         is its bound, which a view's bounds are made of. *)
      check (pat [ Op.Range ] ~name:"r") "r" (fun r ->
          List.compare_length_with (src r) 1 = 0
          && loop r
          && loop_bound (nth r 0));
      check (pat [ Op.End ] ~name:"e") "e" (fun e ->
          op (nth e 0) = Op.Call
          && List.for_all (fun r -> op r = Op.Range && loop r) (List.tl (src e)));
      check
        (pat [ Op.Backedge ] ~name:"e"
           ~src:[ pat [ Op.Call ]; Upat.wild; Upat.wild ])
        "e"
        (fun e ->
          let r = nth e 1 in
          (op r = Op.Range && loop r) || op r = Op.Const);
      (* A call reads a run of storage, or in a loop a view of storage that
         moves with the loop's ranges, its bounds weak integer arithmetic on
         them. *)
      check (pat [ Op.Shrink ] ~allow_any_len:true ~name:"v") "v" (fun v ->
          match Nodes.to_list (ranges v) with
          | [] -> Shape.run_of_storage v
          | rs -> List.for_all loop rs);
      check
        (pat [ Op.Add; Op.Mul ] ~dtype:[ Dtype.Weak_int ] ~name:"x")
        "x"
        (fun x -> List.for_all loop_bound (src x));
      check
        (pat [ Op.Call ]
           ~src:[ Upat.v ~op:opaque_call_bodies () ]
           ~allow_any_len:true ~name:"x")
        "x" args_fit;
      accept
        (pat [ Op.After ] ~allow_any_len:true
           ~src:
             [
               Upat.v
                 ~op:
                   (Op.Set.union Op.Set.movement
                      (ops
                         Op.
                           [
                             Param;
                             After;
                             Buffer;
                             Alloc;
                             Bitcast;
                             Reshape;
                           ]))
                 ();
             ]);
    ])
