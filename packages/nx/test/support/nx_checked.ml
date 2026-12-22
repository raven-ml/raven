(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A kernel library behind Nx_kernel's rules: a call that does not fit raises
   {!Unfit}, naming what does not, before it reaches the library. A library
   trusts its caller, so this is where a call nx makes that does not fit is
   seen: {!Nx_support.devices} puts it around a set's kernels. *)

module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module N = Nx_kernel
module S = Nx_kernel.Shape

exception Unfit of string

let unfit fmt = Format.kasprintf (fun s -> raise (Unfit s)) fmt

module Make (K : N.S) : N.S = struct
  let name = K.name
  let computes_on = K.computes_on
  let shape a = Iarray.to_array (L.shape (A.layout a))
  let shape_any (A.Any a) = shape a
  let rank a = L.rank (A.layout a)
  let any_dtype (A.Any a) = D.Any (A.dtype a)

  (* [want], the shapes {!Nx_kernel.Shape} gives, are [got]. *)
  let fits what want got =
    match want with
    | Ok s ->
        if s <> got then unfit "%s: a destination's or operand's shape" what
    | Error why -> unfit "%s: %s" what why

  let takes what ok = if not ok then unfit "%s: a dtype" what

  let contiguous what d =
    if not (L.is_contiguous (A.layout d)) then
      unfit "%s: %a is not C-contiguous" what L.pp (A.layout d)

  let holds what dt v =
    if not (D.holds dt v) then
      unfit "%s: a fill %s does not hold" what (D.name dt)

  (* [d] and [x] place every index at the same bits of one memory. *)
  let identical (A.Any d) (A.Any x) =
    D.bits (A.dtype d) = D.bits (A.dtype x)
    && L.equal (A.layout d) (A.layout x)
    && Rig.Buffer.overlaps (A.buffer d) (A.buffer x)

  (* The arrays of a call lie on one device, one of the library's. No
     destination of [dsts] is one of [reads]; [own], which the kernel reads only
     at the result's own index, may be one. *)
  let together ?(own = []) what dsts reads =
    let arrays = dsts @ own @ reads in
    (match arrays with
    | [] -> ()
    | A.Any a :: rest ->
        let d = A.device a in
        if not (K.computes_on d) then unfit "%s: arrays on %a" what Rig.pp d;
        List.iter
          (fun (A.Any x) ->
            if not (Rig.equal (A.device x) d) then
              unfit "%s: arrays on %a and %a" what Rig.pp d Rig.pp (A.device x))
          rest);
    if List.exists (fun d -> List.exists (identical d) reads) dsts then
      unfit "%s: a destination is an operand read at other indices" what

  let arrays =
    {
      N.arrays = Iarray.length;
      dtype = (fun a i -> any_dtype (Iarray.get a i));
    }

  let array_of : N.load -> A.any = function
    | Plain x -> Any x
    | Padded { x; _ } -> Any x

  let loads_of =
    {
      N.arrays = Iarray.length;
      dtype = (fun a i -> any_dtype (array_of (Iarray.get a i)));
    }

  let written = Iarray.to_list
  let reads loads = List.map array_of (Iarray.to_list loads)

  (* A map's loads, those it reads at the result's own index first. *)
  let own_loads loads =
    let plain = function N.Plain _ -> true | N.Padded _ -> false in
    let own, others = List.partition plain (Iarray.to_list loads) in
    (List.map array_of own, List.map array_of others)

  let given x = List.map (fun x -> A.Any x) (Option.to_list x)

  let reductions =
    {
      N.reductions = Iarray.length;
      kind = (fun rs i -> fst (Iarray.get rs i));
      output = (fun rs i -> snd (Iarray.get rs i));
    }

  let refused what = function
    | Some (_, why) -> unfit "%s: %s" what why
    | None -> ()

  (* Each load has the loop's shape [y] once loaded, and each destination
     [want]. *)
  let loop what y loads want dsts =
    Iarray.iter
      (function
        | N.Plain x -> fits what (Ok y) (shape x)
        | N.Padded { x; pad; fill } ->
            holds what (A.dtype x) fill;
            fits what (S.padded pad (shape x)) y)
      loads;
    Iarray.iter (fun d -> fits what want (shape_any d)) dsts

  let first dsts =
    if Iarray.length dsts = 0 then [||] else shape_any (Iarray.get dsts 0)

  let map p ~dsts loads =
    let own, others = own_loads loads in
    together "map" ~own (written dsts) others;
    let y = first dsts in
    refused "map"
      (N.map_refusal p ~rank:(Array.length y) ~dsts:arrays dsts ~loads:loads_of
         loads);
    if Iarray.length dsts > 0 then loop "map" y loads (Ok y) dsts;
    K.map p ~dsts loads

  let reduce p ~shape ~axes rs ~dsts loads =
    together "reduce" (written dsts) (reads loads);
    let y = Iarray.to_array shape in
    refused "reduce"
      (N.reduce_refusal p ~rank:(Array.length y) ~reductions rs ~dsts:arrays
         dsts ~loads:loads_of loads);
    loop "reduce" y loads (S.reduce ~axes ~reductions rs y) dsts;
    K.reduce p ~shape ~axes rs ~dsts loads

  let scan ?carry p ~axis ((r, k) as rk) ~dsts loads =
    together "scan" (written dsts) (reads loads @ Option.to_list carry);
    let y = first dsts in
    refused "scan"
      (N.scan_refusal p ~rank:(Array.length y) r ~output:k ~dsts:arrays dsts
         ?carry:(Option.map any_dtype carry)
         ~loads:loads_of loads);
    loop "scan" y loads (S.scan ~axis y) dsts;
    Option.iter (fun c -> fits "scan" (S.carry ~axis y) (shape_any c)) carry;
    K.scan ?carry p ~axis rk ~dsts loads

  let gather ~axis ~dst idx x =
    together "gather" [ Any dst ] [ Any idx; Any x ];
    contiguous "gather" dst;
    fits "gather" (S.gather ~axis (shape idx) (shape x)) (shape dst);
    K.gather ~axis ~dst idx x

  let gather_ranges ~dst ~starts ~ends x =
    together "gather_ranges" [ Any dst ] [ Any starts; Any ends; Any x ];
    contiguous "gather_ranges" dst;
    let y = shape dst and a = rank starts - 1 in
    let size = if a >= 0 && a < Array.length y then y.(a) else -1 in
    fits "gather_ranges"
      (S.gather_ranges ~size (shape starts) (shape ends) (shape x))
      y;
    K.gather_ranges ~dst ~starts ~ends x

  let adds x = N.Prog.accepts2 (Binary Add) (A.dtype x)

  let scatter (c : N.combine) ~unique ~axis ~dst ~into idx u =
    together "scatter" ~own:[ Any into ] [ Any dst ] [ Any idx; Any u ];
    contiguous "scatter" dst;
    takes "scatter" (c <> Add || adds u);
    fits "scatter"
      (S.scatter ~axis (shape into) (shape idx) (shape u))
      (shape dst);
    K.scatter c ~unique ~axis ~dst ~into idx u

  let sort ~axis ~descending ~values ~positions x =
    together "sort" [ Any values; Any positions ] [ Any x ];
    contiguous "sort" values;
    contiguous "sort" positions;
    let y = shape values in
    let k =
      if axis >= 0 && axis < Array.length y then Some y.(axis) else None
    in
    fits "sort" (S.sort ~axis ~k (shape x)) y;
    fits "sort" (Ok y) (shape positions);
    K.sort ~axis ~descending ~values ~positions x

  let unique ~ids ~first ~counts ~count keys =
    together "unique" [ Any ids; Any first; Any counts; Any count ] [ Any keys ];
    List.iter (contiguous "unique") [ ids; first; counts; count ];
    let size = match shape first with [| n |] -> n | _ -> -1 in
    fits "unique"
      (S.unique ~size (shape keys))
      (shape ids, shape first, shape count);
    fits "unique" (Ok (shape first)) (shape counts);
    K.unique ~ids ~first ~counts ~count keys

  (* The first piece, read at the result's own index where its region is the
     whole result, and the others. *)
  let own_piece dst pieces =
    let whole (r : Nx_array.Move.range) d =
      r.start = 0 && r.count = d && (r.step = 1 || d <= 1)
    in
    let any (_, x) = A.Any x in
    match Iarray.to_list pieces with
    | (region, x) :: rest
      when Array.length (shape dst) = Iarray.length region
           && Array.for_all2 whole (Iarray.to_array region) (shape dst) ->
        ([ A.Any x ], List.map any rest)
    | pieces -> ([], List.map any pieces)

  let assemble ~fill ~dst pieces =
    let own, others = own_piece dst pieces in
    together "assemble" ~own [ Any dst ] others;
    contiguous "assemble" dst;
    holds "assemble" (A.dtype dst) fill;
    let ps = Iarray.to_array pieces in
    fits "assemble"
      (S.assemble (shape dst) (Array.map fst ps))
      (Array.map (fun (_, x) -> shape x) ps);
    K.assemble ~fill ~dst pieces

  let fold p ~dst x =
    together "fold" [ Any dst ] [ Any x ];
    contiguous "fold" dst;
    takes "fold" (adds x);
    fits "fold" (S.padded p (shape dst)) (shape x);
    K.fold p ~dst x

  let operands segments (a : N.operand) (b : N.operand) =
    let scale (o : N.operand) =
      match o.scale with
      | None -> []
      | Some (N.Exponent e) -> [ A.Any e ]
      | Some (N.Value v) -> [ A.Any v ]
    in
    let ids =
      match segments with
      | None -> []
      | Some (N.Rows { ids; _ }) | Some (N.Contracting { ids; _ }) ->
          [ A.Any ids ]
    in
    (a.array :: b.array :: scale a) @ scale b @ ids

  let contract ~batch ~contracting ~segments ~acc ~dst ~init a b =
    together "contract" ~own:(given init) [ Any dst ] (operands segments a b);
    let scaled (o : N.operand) =
      ( shape_any o.array,
        Option.map
          (function N.Exponent e -> shape e | N.Value v -> shape v)
          o.scale )
    in
    let shapes =
      Option.map
        (function
          | N.Rows r -> N.Rows { r with ids = shape r.ids }
          | N.Contracting c -> N.Contracting { c with ids = shape c.ids })
        segments
    in
    contiguous "contract" dst;
    let (D.Any dt) = acc in
    takes "contract" (N.accumulates dt);
    takes "contract"
      (N.scales dt || (Option.is_none a.scale && Option.is_none b.scale));
    let want =
      S.contract ~batch ~contracting ~segments:shapes (scaled a) (scaled b)
    in
    fits "contract" want (shape dst);
    Option.iter (fun i -> fits "contract" want (shape i)) init;
    K.contract ~batch ~contracting ~segments ~acc ~dst ~init a b

  let c2c d ~axes ~dst x =
    together "c2c" [ Any dst ] [ Any x ];
    contiguous "c2c" dst;
    fits "c2c" (S.c2c ~axes (shape x)) (shape dst);
    K.c2c d ~axes ~dst x

  let r2c ~axes ~dst x =
    together "r2c" [ Any dst ] [ Any x ];
    contiguous "r2c" dst;
    takes "r2c" (N.same_precision (A.dtype x) (A.dtype dst));
    fits "r2c" (S.r2c ~axes (shape x)) (shape dst);
    K.r2c ~axes ~dst x

  let c2r ~axes ~dst x =
    together "c2r" [ Any dst ] [ Any x ];
    contiguous "c2r" dst;
    takes "c2r" (N.same_precision (A.dtype x) (A.dtype dst));
    let y = shape dst and last = Iarray.length axes - 1 in
    let a = if last >= 0 then Iarray.get axes last else -1 in
    let n = if a >= 0 && a < Array.length y then y.(a) else -1 in
    fits "c2r" (S.c2r ~axes ~n (shape x)) y;
    K.c2r ~axes ~dst x

  (* A routine's matrix dtype, and its other results' against it. *)
  let full what a = takes what (N.full_precision (A.dtype a))
  let paired what a r = takes what (N.same_precision (A.dtype a) (A.dtype r))

  let cholesky t ~dst a =
    together "cholesky" [ Any dst ] [ Any a ];
    contiguous "cholesky" dst;
    full "cholesky" a;
    fits "cholesky" (S.cholesky (shape a)) (shape dst);
    K.cholesky t ~dst a

  let lu ~lu ~pivots ~perm a =
    together "lu" [ Any lu; Any pivots; Any perm ] [ Any a ];
    contiguous "lu" lu;
    contiguous "lu" pivots;
    contiguous "lu" perm;
    full "lu" a;
    fits "lu" (S.lu (shape a)) (shape lu, shape pivots, shape perm);
    K.lu ~lu ~pivots ~perm a

  (* The factors [f] gives, reduced or complete: whichever are [got]. *)
  let either f got =
    let reduced = f N.Reduced in
    if reduced = Ok got then reduced else f N.Complete

  let qr ~q ~r a =
    together "qr" [ Any q; Any r ] [ Any a ];
    contiguous "qr" q;
    contiguous "qr" r;
    full "qr" a;
    let got = (shape q, shape r) in
    fits "qr" (either (fun f -> S.qr f (shape a)) got) got;
    K.qr ~q ~r a

  let vectors_of = function
    | None -> []
    | Some (~u, ~vh) -> [ A.Any u; A.Any vh ]

  let svd ~s ?vectors a =
    together "svd" (A.Any s :: vectors_of vectors) [ Any a ];
    contiguous "svd" s;
    full "svd" a;
    paired "svd" a s;
    (match vectors with
    | None ->
        fits "svd"
          (Result.map (fun (s, _, _) -> s) (S.svd Reduced (shape a)))
          (shape s)
    | Some (~u, ~vh) ->
        contiguous "svd" u;
        contiguous "svd" vh;
        let got = (shape s, shape u, shape vh) in
        fits "svd" (either (fun f -> S.svd f (shape a)) got) got);
    K.svd ~s ?vectors a

  let eigen what w v a =
    full what a;
    contiguous what w;
    paired what a w;
    match v with
    | None -> fits what (Result.map fst (S.eigh (shape a))) (shape w)
    | Some v ->
        contiguous what v;
        paired what a v;
        fits what (S.eigh (shape a)) (shape w, shape v)

  let eigh ~w ?v a =
    together "eigh" (A.Any w :: given v) [ Any a ];
    eigen "eigh" w v a;
    K.eigh ~w ?v a

  let eig ~w ?v a =
    together "eig" (A.Any w :: given v) [ Any a ];
    eigen "eig" w v a;
    K.eig ~w ?v a

  let solve_triangular t ~adjoint ~unit_diagonal ~dst a b =
    together "solve_triangular" [ Any dst ] [ Any a; Any b ];
    contiguous "solve_triangular" dst;
    full "solve_triangular" a;
    fits "solve_triangular" (S.solve_triangular (shape a) (shape b)) (shape dst);
    K.solve_triangular t ~adjoint ~unit_diagonal ~dst a b

  let kept (kv : _ N.kv) =
    match kv with
    | Dense { k; v } -> [ A.Any k; A.Any v ]
    | Paged { k; v; table; rows } ->
        A.Any k :: A.Any v :: A.Any table :: given rows

  let attention p ~scale ~o ~lse ?lengths ?starts q kv loads =
    together "attention" [ Any o; Any lse ]
      (A.Any q
      :: (kept kv @ given lengths @ given starts @ Iarray.to_list loads));
    contiguous "attention" o;
    contiguous "attention" lse;
    refused "attention"
      (N.attention_refusal p ~q:(A.dtype q) ~rank:(rank q) ~o:(A.dtype o)
         ~acc:(A.dtype lse) ~loads:arrays loads);
    let shapes : _ N.kv =
      match (kv : _ N.kv) with
      | Dense { k; v } -> Dense { k = shape k; v = shape v }
      | Paged { k; v; table; rows } ->
          Paged
            {
              k = shape k;
              v = shape v;
              table = shape table;
              rows = Option.map shape rows;
            }
    in
    fits "attention"
      (S.attention (shape q) shapes ~lengths:(Option.map shape lengths)
         ~starts:(Option.map shape starts)
         (Array.map shape_any (Iarray.to_array loads)))
      (shape o, shape lse);
    K.attention p ~scale ~o ~lse ?lengths ?starts q kv loads
end
