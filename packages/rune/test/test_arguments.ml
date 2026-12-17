(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What every entry point refuses of its arguments and of its function's
   results: an array every operation refuses, in nx's words under the entry
   point's name. And what it takes: an array of a live interpretation, a handle,
   and where it reads forms alone, a stand-in. *)

open Windtrap
module T = Nx.Ptree

type ('v, 's, 'd) Nx.Prim.payload +=
  | Stands_for : ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.Prim.payload

let f32 = Nx.float32
let x = Nx.create f32 [| 2 |] [| 1.; 2. |]
let rows = Nx.create f32 [| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6. |]
let one = Nx.scalar f32 1.
let index = Nx.scalar Nx.int32 0l
let yes = Nx.scalar Nx.bool true
let two = T.pair T.tensor T.tensor
let of_two = T.(two @-> returns tensor)
let of_one = T.(tensor @-> returns tensor)

(* An interpretation's rule that computes on what its values stand for. *)
let standing i ~by op =
  let read (type v s d) (y : (v, s, d) Nx.t) : (v, s, d) Nx.t =
    match Nx.Prim.payload i y with Some (Stands_for x) -> x | _ -> y
  in
  Nx.Prim.eval ~by (Nx.Prim.map read op)

(* The kinds of array every operation refuses. *)
type kind = Inert | Returned | Dead | Stand_in

let kinds = [ Inert; Returned; Dead; Stand_in ]
let sentence = "a stand-in of Test.inert, which only Test.reader reads"
let stand i like = Nx.Prim.traced i (Nx.Prim.form like) (Stands_for like)

(* [k bad] where [bad], of [like]'s form, is of [kind]: a value of an inert
   interpretation, of one that has returned, a donated array, or a stand-in of
   [eval_shape]. *)
let with_bad kind like k =
  match kind with
  | Inert -> k (stand (Nx.Prim.inert ~name:"Test.inert" sentence) like)
  | Returned ->
      k
        (Nx.Prim.interpret ~name:"Test.gone" Values standing (fun i ->
             stand i like))
  | Dead ->
      let bad = Nx.copy like in
      ignore (Nx.donate bad);
      k bad
  | Stand_in -> k (Rune.eval_shape T.tensor T.tensor Nx.copy like)

(* What an operation says of such a value of [like]'s form, after its name. *)
let refusal kind like =
  match kind with
  | Inert -> sentence
  | Returned -> "a value of Test.gone, used after Test.gone returned"
  | Dead ->
      Format.asprintf "%s %a was donated"
        (Nx.Dtype.name (Nx.dtype like))
        Nx.pp_shape (Nx.shape like)
  | Stand_in ->
      "a value of Rune.eval_shape, used after Rune.eval_shape returned"

let kind_name = function
  | Inert -> "inert"
  | Returned -> "returned"
  | Dead -> "donated"
  | Stand_in -> "a stand-in"

(* [k bad] where [bad], of [like]'s form, is a value of a live interpretation
   that is not around [k]: [k] runs on a domain started in its extent. *)
let outside like k =
  Nx.Prim.interpret ~name:"Test.live" Values standing (fun i ->
      let bad = stand i like in
      Domain.join (Domain.spawn (fun () -> k bad)))

let used_outside = "a value of Test.live, used outside Test.live's extent"

(* An entry point given an array of [like]'s form among its arguments, in a
   structure where it takes one: [by] names it in messages. Each function reads
   every leaf, so that the entry point computes where it takes the array. *)
type entry =
  | Entry : {
      by : string;
      at : string;  (** Which argument, where the entry point has several. *)
      forms : bool;  (** Whether it takes a stand-in there. *)
      like : ('v, 's, Nx.host) Nx.t;
      call : ('v, 's, Nx.host) Nx.t -> unit;
    }
      -> entry

let entry ?(at = "") ?(forms = false) by like call =
  Entry { by; at; forms; like; call = (fun bad -> ignore (call bad)) }

let sum2 (a, b) = Nx.sum (Nx.mul a b)
let add2 (a, b) = Nx.add a b
let both c = (c, c)
let far a = Nx.less (Nx.scalar f32 100.) (Nx.sum a)
let then_ () = x
let else_ () = Nx.neg x

let entries =
  [
    entry "Rune.jvp" ~at:"parameters" x (fun b ->
        Rune.jvp two T.tensor add2 (x, b) (x, x));
    entry "Rune.jvp" ~at:"tangents" x (fun b ->
        Rune.jvp two T.tensor add2 (x, x) (x, b));
    entry "Rune.grad" x (fun b -> Rune.grad two sum2 (x, b));
    entry "Rune.value_and_grad" x (fun b -> Rune.value_and_grad two sum2 (x, b));
    entry "Rune.value_and_grad_aux" x (fun b ->
        Rune.value_and_grad_aux two T.tensor (fun a -> (sum2 a, fst a)) (x, b));
    entry "Rune.vjp" x (fun b -> Rune.vjp two T.tensor add2 (x, b));
    entry "Rune.linearize" x (fun b -> Rune.linearize two T.tensor add2 (x, b));
    entry "Rune.linear_transpose" ~forms:true x (fun b ->
        Rune.linear_transpose two T.tensor add2 (x, b));
    entry "Rune.check_grads" x (fun b -> Rune.check_grads two sum2 (x, b));
    entry "Rune.custom_jvp" x (fun b ->
        Rune.custom_jvp two T.tensor (fun a -> (add2 a, add2)) (x, b));
    entry "Rune.custom_vjp" x (fun b ->
        Rune.custom_vjp two T.tensor (fun a -> (add2 a, both)) (x, b));
    entry "Rune.custom_transpose" x (fun b ->
        Rune.custom_transpose two T.tensor add2 ~transpose:both (x, b));
    entry "Rune.check_transpose" ~forms:true x (fun b ->
        Rune.check_transpose two T.tensor add2 ~transpose:both (x, b));
    entry "Rune.vmap" rows (fun b -> Rune.vmap of_two add2 (rows, b));
    entry "Rune.scan" ~at:"init" x (fun b ->
        Rune.scan two T.tensor T.tensor
          (fun (a, c) r -> ((Nx.add a r, c), Nx.add a c))
          ~init:(x, b) rows);
    entry "Rune.scan" ~at:"xs" rows (fun b ->
        Rune.scan T.tensor two T.tensor
          (fun a (r, q) -> (Nx.add a r, Nx.add a q))
          ~init:x (rows, b));
    entry "Rune.iterate" x (fun b ->
        Rune.iterate two ~max:2
          ~until:(fun (a, _) -> far a)
          (fun (a, c) -> (Nx.add a c, c))
          (x, b));
    entry "Rune.switch" index (fun b -> Rune.switch T.tensor b [ then_; else_ ]);
    entry "Rune.cond" yes (fun b -> Rune.cond T.tensor b then_ else_);
    entry "Rune.callback" x (fun b -> Rune.callback of_two ~like:x add2 (x, b));
    entry "Rune.callback" ~at:"like" ~forms:true x (fun b ->
        Rune.callback of_one ~like:b Nx.neg x);
    entry "Rune.Total.collect" ~at:"init" x (fun b ->
        Rune.Total.collect (Rune.Total.make ()) ~init:b (fun () -> ()));
    entry "Rune.remat" x (fun b -> Rune.remat of_two add2 (x, b));
    entry "Rune.jit" x (fun b -> Rune.jit of_two add2 (x, b));
    entry "Rune.program" ~forms:true x (fun b ->
        Rune.program two T.tensor add2 (x, b));
    entry "Rune.eval_shape" ~forms:true x (fun b ->
        Rune.eval_shape two T.tensor add2 (x, b));
    entry "Rune.footprint" ~forms:true x (fun b ->
        Rune.footprint of_two add2 (x, b));
    entry "Rune.jvp'" ~at:"argument" x (fun b -> Rune.jvp' Nx.neg b x);
    entry "Rune.jvp'" ~at:"tangent" x (fun b -> Rune.jvp' Nx.neg x b);
    entry "Rune.jacfwd'" x (fun b -> Rune.jacfwd' Nx.neg b);
    entry "Rune.grad'" x (fun b -> Rune.grad' Nx.sum b);
    entry "Rune.value_and_grad'" x (fun b -> Rune.value_and_grad' Nx.sum b);
    entry "Rune.vjp'" x (fun b -> Rune.vjp' Nx.neg b);
    entry "Rune.jacrev'" x (fun b -> Rune.jacrev' Nx.neg b);
    entry "Rune.scan'" ~at:"init" x (fun b ->
        Rune.scan' (fun a r -> (Nx.add a r, a)) ~init:b rows);
    entry "Rune.scan'" ~at:"xs" rows (fun b ->
        Rune.scan' (fun a r -> (Nx.add a r, a)) ~init:x b);
    entry "Rune.iterate'" x (fun b -> Rune.iterate' ~max:2 ~until:far Nx.neg b);
    entry "Rune.cond'" yes (fun b -> Rune.cond' b then_ else_);
    entry "Rune.vmap'" rows (fun b -> Rune.vmap' Nx.neg b);
    entry "Rune.jit'" x (fun b -> Rune.jit' Nx.neg b);
  ]

(* A differentiation whose function returns an array of [like]'s form. Each
   returned a zero derivative, of an array no operation computed. *)
let zero_derivatives =
  [
    entry "Rune.jvp" x (fun b -> Rune.jvp T.tensor T.tensor (fun _ -> b) x x);
    entry "Rune.grad" one (fun b -> Rune.grad T.tensor (fun _ -> b) x);
    entry "Rune.value_and_grad" one (fun b ->
        Rune.value_and_grad T.tensor (fun _ -> b) x);
    entry "Rune.vjp" x (fun b -> Rune.vjp T.tensor T.tensor (fun _ -> b) x);
    entry "Rune.linearize" x (fun b ->
        Rune.linearize T.tensor T.tensor (fun _ -> b) x);
    entry "Rune.linear_transpose" ~forms:true x (fun b ->
        Rune.linear_transpose T.tensor T.tensor (fun _ -> b) x);
    entry "Rune.jvp'" x (fun b -> Rune.jvp' (fun _ -> b) x x);
    entry "Rune.jacfwd'" x (fun b -> Rune.jacfwd' (fun _ -> b) x);
    entry "Rune.grad'" one (fun b -> Rune.grad' (fun _ -> b) x);
    entry "Rune.value_and_grad'" one (fun b ->
        Rune.value_and_grad' (fun _ -> b) x);
    entry "Rune.vjp'" x (fun b -> Rune.vjp' (fun _ -> b) x);
    entry "Rune.jacrev'" x (fun b -> Rune.jacrev' (fun _ -> b) x);
  ]

(* Every other entry point whose function returns an array of [like]'s form,
   where [at] says. *)
let results =
  [
    entry "Rune.value_and_grad_aux" ~at:"the objective" one (fun b ->
        Rune.value_and_grad_aux T.tensor T.tensor (fun a -> (b, a)) x);
    entry "Rune.value_and_grad_aux" ~at:"aux" x (fun b ->
        Rune.value_and_grad_aux T.tensor T.tensor (fun a -> (Nx.sum a, b)) x);
    entry "Rune.check_grads" one (fun b ->
        Rune.check_grads T.tensor (fun _ -> b) x);
    entry "Rune.custom_jvp" x (fun b ->
        Rune.custom_jvp T.tensor T.tensor (fun _ -> (b, Fun.id)) x);
    entry "Rune.custom_vjp" x (fun b ->
        Rune.custom_vjp T.tensor T.tensor (fun _ -> (b, Fun.id)) x);
    entry "Rune.custom_transpose" x (fun b ->
        Rune.custom_transpose T.tensor T.tensor (fun _ -> b) ~transpose:Fun.id x);
    entry "Rune.check_transpose" ~at:"the function" x (fun b ->
        Rune.check_transpose T.tensor T.tensor (fun _ -> b) ~transpose:Fun.id x);
    entry "Rune.check_transpose" ~at:"the transpose" x (fun b ->
        Rune.check_transpose T.tensor T.tensor Fun.id ~transpose:(fun _ -> b) x);
    entry "Rune.vmap" x (fun b -> Rune.vmap of_one (fun _ -> b) rows);
    entry "Rune.scan" ~at:"the carry" x (fun b ->
        Rune.scan T.tensor T.tensor T.tensor (fun _ r -> (b, r)) ~init:x rows);
    entry "Rune.scan" ~at:"the row" x (fun b ->
        Rune.scan T.tensor T.tensor T.tensor (fun a _ -> (a, b)) ~init:x rows);
    entry "Rune.iterate" ~at:"the carry" x (fun b ->
        Rune.iterate T.tensor ~max:2 ~until:far (fun _ -> b) x);
    entry "Rune.iterate" ~at:"until" yes (fun b ->
        Rune.iterate T.tensor ~max:2 ~until:(fun _ -> b) Nx.neg x);
    entry "Rune.switch" x (fun b ->
        Rune.switch T.tensor index [ (fun () -> b); else_ ]);
    entry "Rune.cond" x (fun b -> Rune.cond T.tensor yes (fun () -> b) else_);
    entry "Rune.root" ~at:"the solve" x (fun b ->
        Rune.root T.tensor ~residual:Nx.neg (fun () -> b));
    entry "Rune.root" ~at:"the residual, under Rune.jvp'" x (fun b ->
        Rune.jvp'
          (fun _ ->
            Rune.root T.tensor
              ~residual:(fun _ -> b)
              (fun () -> Nx.zeros_like x))
          x x);
    entry "Rune.callback" x (fun b ->
        Rune.callback of_one ~like:x (fun _ -> b) x);
    entry "Rune.remat" x (fun b -> Rune.remat of_one (fun _ -> b) x);
    entry "Rune.jit" x (fun b -> Rune.jit of_one (fun _ -> b) x);
    entry "Rune.program" x (fun b ->
        Rune.program T.tensor T.tensor (fun _ -> b) x);
    entry "Rune.eval_shape" x (fun b ->
        Rune.eval_shape T.tensor T.tensor (fun _ -> b) x);
    entry "Rune.footprint" x (fun b -> Rune.footprint of_one (fun _ -> b) x);
    entry "Rune.scan'" ~at:"the carry" x (fun b ->
        Rune.scan' (fun _ r -> (b, r)) ~init:x rows);
    entry "Rune.scan'" ~at:"the row" x (fun b ->
        Rune.scan' (fun a _ -> (a, b)) ~init:x rows);
    entry "Rune.iterate'" ~at:"the carry" x (fun b ->
        Rune.iterate' ~max:2 ~until:far (fun _ -> b) x);
    entry "Rune.iterate'" ~at:"until" yes (fun b ->
        Rune.iterate' ~max:2 ~until:(fun _ -> b) Nx.neg x);
    entry "Rune.cond'" x (fun b -> Rune.cond' yes (fun () -> b) else_);
    entry "Rune.vmap'" x (fun b -> Rune.vmap' (fun _ -> b) rows);
    entry "Rune.jit'" x (fun b -> Rune.jit' (fun _ -> b) x);
    (* A construct inside a transformation names itself. *)
    entry "Rune.root" ~at:"the linear solve, under Rune.jvp'" x (fun b ->
        Rune.jvp'
          (fun t ->
            Rune.root T.tensor
              ~linear_solve:(fun _ _ -> b)
              ~residual:(fun y -> Nx.sub y t)
              (fun () -> Nx.copy x))
          x x);
    entry "Rune.scan'" ~at:"the carry, under Rune.jit'" x (fun b ->
        Rune.jit' (fun a -> fst (Rune.scan' (fun _ r -> (b, r)) ~init:a rows)) x);
    entry "Rune.cond'" ~at:"under Rune.vmap'" x (fun b ->
        Rune.vmap' (fun r -> Rune.cond' yes (fun () -> b) (fun () -> r)) rows);
    entry "Rune.remat" ~at:"under Rune.grad'" x (fun b ->
        Rune.grad' (fun a -> Nx.sum (Rune.remat of_one (fun _ -> b) a)) x);
    entry "Rune.custom_jvp" ~at:"under Rune.jvp'" x (fun b ->
        Rune.jvp' (Rune.custom_jvp T.tensor T.tensor (fun _ -> (b, Fun.id))) x x);
    entry "Rune.custom_jvp" ~at:"under Rune.jit'" x (fun b ->
        Rune.jit' (Rune.custom_jvp T.tensor T.tensor (fun _ -> (b, Fun.id))) x);
    entry "Rune.custom_vjp" ~at:"under Rune.grad'" x (fun b ->
        Rune.grad'
          (fun a ->
            Nx.sum (Rune.custom_vjp T.tensor T.tensor (fun _ -> (b, Fun.id)) a))
          x);
    entry "Rune.custom_transpose" ~at:"under Rune.grad'" x (fun b ->
        Rune.grad'
          (fun a ->
            Nx.sum
              (Rune.custom_transpose T.tensor T.tensor
                 (fun _ -> b)
                 ~transpose:Fun.id a))
          x);
  ]

(* A function rune hands back, given an array of [like]'s form. *)
let handed_back =
  [
    entry "Rune.vjp" ~at:"the pullback" x (fun b ->
        snd (Rune.vjp T.tensor T.tensor Nx.neg x) b);
    entry "Rune.linearize" ~at:"the tangent map" x (fun b ->
        snd (Rune.linearize T.tensor T.tensor Nx.neg x) b);
    entry "Rune.linear_transpose" ~at:"the transpose" x (fun b ->
        Rune.linear_transpose T.tensor T.tensor Nx.neg x b);
    entry "Rune.vjp'" ~at:"the pullback" x (fun b -> snd (Rune.vjp' Nx.neg x) b);
    entry "Rune.root" ~at:"the operator, under Rune.jvp'" x (fun b ->
        Rune.jvp'
          (fun _ ->
            Rune.root T.tensor
              ~linear_solve:(fun op _ -> op b)
              ~residual:Nx.neg
              (fun () -> Nx.zeros_like x))
          x x);
  ]

let rows_of entries =
  List.concat_map (fun e -> List.map (fun kind -> (e, kind)) kinds) entries

let row_name (Entry { by; at; _ }, kind) =
  let at = if at = "" then "" else ", " ^ at in
  Printf.sprintf "%s%s: %s" by at (kind_name kind)

(* A stand-in is taken where the entry point reads forms alone. *)
let test_refuses (Entry { by; forms; like; call; _ }, kind) =
  match kind with
  | Stand_in when forms ->
      if by = "Rune.footprint" then Rune_support.Compiled.here ();
      with_bad kind like call
  | Inert | Returned | Dead | Stand_in ->
      raises
        (Invalid_argument (by ^ ": " ^ refusal kind like))
        (fun () -> with_bad kind like call)

(* A compiled function refuses at each call, a later one that compiles nothing
   included. *)
let test_later_call (kind : kind) =
  Rune_support.Compiled.here ();
  let f = Rune.jit of_two add2 in
  ignore (f (x, x));
  raises
    (Invalid_argument ("Rune.jit: " ^ refusal kind x))
    (fun () -> with_bad kind x (fun b -> ignore (f (x, b))))

(* An array of a live interpretation that is not around the call passes every
   entry point, since an operation takes it elsewhere. The function's first
   operation on it refuses it, under its own name: one row for the
   differentiations, the maps, the loops and the compiled functions. *)
let outside_rows =
  [
    ( "Rune.grad",
      "Nx.mul",
      entry "Rune.grad" x (fun b -> Rune.grad two sum2 (x, b)) );
    ( "Rune.vmap",
      "Nx.add",
      entry "Rune.vmap" rows (fun b -> Rune.vmap of_two add2 (rows, b)) );
    ( "Rune.scan",
      "Nx.add",
      entry "Rune.scan" x (fun b ->
          Rune.scan two T.tensor T.tensor
            (fun (a, c) r -> ((Nx.add a r, c), Nx.add a c))
            ~init:(x, b) rows) );
    ( "Rune.jit",
      "Nx.add",
      entry "Rune.jit" x (fun b -> Rune.jit of_two add2 (x, b)) );
  ]

let test_outside (_, operation, Entry { like; call; _ }) =
  raises
    (Invalid_argument (operation ^ ": " ^ used_outside))
    (fun () -> outside like call)

(* An entry point that reads its arguments' forms alone answers for such an
   array's form. *)
let test_outside_form () =
  equal (array int) [| 2 |]
    (Nx.shape (outside x (fun b -> Rune.eval_shape two T.tensor add2 (x, b))))

(* A stand-in of [eval_shape], where an entry point reads forms alone, gives
   what the array it stands for gives. As a result of [linear_transpose]'s
   function it is a term that does not depend on the argument. *)
let stand_in () = Rune.eval_shape T.tensor T.tensor Nx.neg x

let test_stand_ins () =
  let s = stand_in () in
  equal ~msg:"eval_shape" (array int) [| 2 |]
    (Nx.shape (Rune.eval_shape two T.tensor add2 (x, s)));
  let printed y =
    Format.asprintf "%a" Rune.pp_program (Rune.program two T.tensor add2 (x, y))
  in
  equal ~msg:"program" string (printed x) (printed s);
  let transposed y =
    (Nx.to_array (snd (Rune.linear_transpose two T.tensor add2 (x, y) x))
      : float array)
  in
  equal ~msg:"linear_transpose" (array float_exact) (transposed x)
    (transposed s);
  equal ~msg:"check_transpose" (result unit string) (Ok ())
    (Rune.check_transpose two T.tensor add2 ~transpose:both (x, s));
  equal ~msg:"linear_transpose of a function that returns it"
    (array float_exact) [| 0.; 0. |]
    (Nx.to_array (Rune.linear_transpose T.tensor T.tensor (fun _ -> s) x x))

let test_stand_in_footprint () =
  Rune_support.Compiled.here ();
  let bytes y =
    List.map (fun (r, b) -> (Rig.name r, b)) (Rune.footprint of_two add2 (x, y))
  in
  equal (list (pair string int)) (bytes x) (bytes (stand_in ()))

(* An array of an interpretation around the call is an argument as any other:
   the entry point's operations on it are that interpretation's. *)
let test_takes_traced () =
  let doubled = Nx.create f32 [| 2 |] [| 2.; 4. |] in
  let inside k =
    Nx.Prim.interpret ~name:"Test.around" Values standing (fun i ->
        k (Nx.Prim.traced i (Nx.Prim.form x) (Stands_for x)))
  in
  let values y = (Nx.to_array y : float array) in
  equal ~msg:"Rune.remat" (array float_exact) (values doubled)
    (values (inside (fun w -> Rune.remat of_two add2 (x, w))));
  equal ~msg:"Rune.eval_shape" (array int) [| 2 |]
    (Nx.shape (inside (fun w -> Rune.eval_shape two T.tensor add2 (x, w))));
  equal ~msg:"Rune.grad' under Rune.vmap'" (array float_exact)
    [| 2.; 4.; 6.; 8.; 10.; 12. |]
    (values
       (Rune.vmap' (fun r -> Rune.grad' (fun a -> Nx.sum (Nx.mul a a)) r) rows))

(* A representation whose walk refuses its values, under the function that walks
   and the value's path, as a packed matrix's exchange does. *)
let refusing =
  let walk (type v s w r a b d e) ~by (c : (a, b, d, e) T.Walk.cursor)
      (_ : (w, r) Nx.dtype) (y : (v, s, d) Nx.t) : (w, r, e) Nx.t =
    let p = T.Walk.path c in
    let by =
      if T.Path.equal p T.Path.root then by else by ^ ": " ^ T.Path.to_string p
    in
    match Nx.Prim.refusal ~by y with
    | Some m -> invalid_arg m
    | None -> invalid_arg "Test.refusing: not its value"
  in
  Nx.Prim.represent ~name:"Test.refusing" ~refusal:sentence ~walk:{ walk }
    { answer = (fun ~by:_ _ -> None) }

(* An entry point that walks its arguments names itself to a walk that refuses
   one, before its function runs. *)
let test_refusing_walk () =
  let bad = stand refusing x and bad_rows = stand refusing rows in
  let refused by path = Invalid_argument (by ^ ": " ^ path ^ ": " ^ sentence) in
  (* A signature's paths start at its argument's index. *)
  raises ~msg:"Rune.jit" (refused "Rune.jit" "0.1") (fun () ->
      Rune.jit of_two add2 (x, bad));
  raises ~msg:"Rune.grad" (refused "Rune.grad" "1") (fun () ->
      Rune.grad two sum2 (x, bad));
  (* A walk of a result or of a mapped argument names the entry point, at a path
     its own structure gives. *)
  let by entry = function
    | Invalid_argument m ->
        String.starts_with ~prefix:(entry ^ ": ") m
        && String.ends_with ~suffix:sentence m
    | _ -> false
  in
  raises_match ~msg:"Rune.jit, a result" (by "Rune.jit") (fun () ->
      Rune.jit of_one (fun _ -> bad) x);
  raises_match ~msg:"Rune.vjp, an argument" (by "Rune.vjp") (fun () ->
      Rune.vjp two T.tensor add2 (x, bad));
  raises_match ~msg:"Rune.vjp, a result" (by "Rune.vjp") (fun () ->
      Rune.vjp T.tensor T.tensor (fun _ -> bad) x);
  raises_match ~msg:"Rune.jvp, an argument" (by "Rune.jvp") (fun () ->
      Rune.jvp two T.tensor add2 (x, bad) (x, x));
  raises_match ~msg:"Rune.jvp, a result" (by "Rune.jvp") (fun () ->
      Rune.jvp T.tensor T.tensor (fun _ -> bad) x x);
  raises_match ~msg:"Rune.vmap, an argument" (by "Rune.vmap") (fun () ->
      Rune.vmap of_two add2 (rows, bad_rows));
  raises_match ~msg:"Rune.vmap, a result" (by "Rune.vmap") (fun () ->
      Rune.vmap of_one (fun _ -> bad) rows)

(* A handle is an argument until a consumer takes its memory. *)
let test_takes_handle () =
  let h = Nx.donate (Nx.copy x) in
  equal ~msg:"its gradient" (array float_exact) [| 1.; 1. |]
    (Nx.to_array (Rune.grad' Nx.sum h))

let () =
  exit
    (run "rune arguments"
       [
         cases
           "an entry point refuses an argument every operation refuses, under \
            its own name"
           ~id:row_name (rows_of entries) test_refuses;
         cases
           "a differentiation refuses a result every operation refuses, where \
            it returned a zero derivative"
           ~id:row_name (rows_of zero_derivatives) test_refuses;
         cases
           "an entry point refuses a result every operation refuses, under its \
            own name"
           ~id:row_name (rows_of results) test_refuses;
         cases
           "a function rune hands back refuses its argument under the entry \
            point's name"
           ~id:row_name (rows_of handed_back) test_refuses;
         cases "a compiled function refuses at a later call" ~id:kind_name kinds
           test_later_call;
         cases
           "an array used outside its interpretation's extent is refused by \
            the function's first operation on it"
           ~id:(fun (name, _, _) -> name)
           outside_rows test_outside;
         test "eval_shape answers for the form of an array used outside"
           test_outside_form;
         test "a stand-in gives what the array it stands for gives"
           test_stand_ins;
         test "a stand-in is an argument of footprint" test_stand_in_footprint;
         test "an entry point takes an array that code around the call traces"
           test_takes_traced;
         test "an entry point takes a handle" test_takes_handle;
         test
           "an entry point names itself to a representation's walk that \
            refuses an argument"
           test_refusing_walk;
       ])
