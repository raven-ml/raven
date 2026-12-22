(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A call's family plans it as calls ({!Launch}), each one submission of its
   launches, and the door submits them in order. The caller passes a call that
   fits (nx_kernel.mli), which nothing here checks:

   map --> device (Rig.Local) --> Loop.map --> calls --> door
   --> per call: the submission of its key, its stand-ins bound to the
       device's workspace and tickets, its launches' values --> Rig.submit

   A call that finds every cache warm allocates its plan, its launches,
   their buffers and the door's work, and nothing that outlives it. *)

module A = Nx_array
module D = Nx_array.Dtype
module Sub = Rig.Submission

let name = "nx.cuda"

external cubin : string -> string option = "nx_cuda_cubin"

(* Devices *)

(* A device keeps two buffers, each named [Read_write] by every call that uses
   it, so rig orders those calls: the workspace, which holds a call's packed
   operands and split sums, grows to [kept] bytes and is kept, a call that
   needs more taking a buffer of its own; the tickets of split sums are zero
   words, which every call leaves zero: combine.cuh's and loop.cu's last
   block stores its ticket back to zero, so no launch zeroes them. They too
   grow to [kept] bytes, a call that needs more taking zeros of its own. *)
let kept = 64 * 1024 * 1024

(* What this library keeps for a device [rig]: [subs] holds the
   submissions of the calls made, by their key ({!Launch.key}), a cache for
   each first kernel; [fft] the transforms' plans of lines. *)
type device = {
  rig : Rig.t;
  image : Rig.Image.t;
  workspace : Rig.Buffer.t Atomic.t;
  tickets : Rig.Buffer.t Atomic.t;
  subs : (int array, Sub.t) Cache.t array;
  fft : Fft.cache;
}

(* A device of an architecture [cubin] serves, whose queues run launches. *)
let load d =
  match cubin (Rig.arch d) with
  | None -> None
  | Some bin -> (
      match Rig.Image.load d bin with
      | Error _ -> None
      | Ok image ->
          Some
            {
              rig = d;
              image;
              workspace = Atomic.make (Rig.Buffer.create d 0);
              tickets = Atomic.make (Rig.Buffer.create d 0);
              subs =
                Array.init (Array.length Kernels.kernels) (fun _ ->
                    Cache.make ());
              fft = Fft.cache d;
            })

(* Each device's [load], [None] where it does not compute. *)
let devices = Rig.Local.new_key load
let device d = Rig.Local.get devices d
let computes_on d = Option.is_some (device d)

(* [cell]'s buffer of at least [need] bytes, grown to twice its length or
   [need] by [make] at most [cap]. A race stores only a larger one, so it
   never shrinks. A call whose buffer is large enough reads it without
   reaching here, which would allocate [make]'s closure. *)
let grow cell need ~cap make =
  let w = Atomic.get cell in
  let fresh = make (Int.min cap (Int.max need (2 * Rig.Buffer.length w))) in
  let rec store () =
    let w = Atomic.get cell in
    if Rig.Buffer.length w >= need then w
    else if Atomic.compare_and_set cell w fresh then fresh
    else store ()
  in
  store ()

let workspace dv need =
  let w = Atomic.get dv.workspace in
  if Rig.Buffer.length w >= need then w
  else if need > kept then Rig.Buffer.create dv.rig need
  else grow dv.workspace need ~cap:kept (Rig.Buffer.create dv.rig)

let zeros d bytes =
  let b = Rig.Buffer.create d bytes in
  Rig.Buffer.fill b '\000';
  b

let tickets dv need =
  let w = Atomic.get dv.tickets in
  if Rig.Buffer.length w >= need then w
  else if need > kept then zeros dv.rig need
  else grow dv.tickets need ~cap:kept (zeros dv.rig)

(* Submissions

   A device keeps the submission of each call's key ({!Launch.key}), made at
   its first use, in a cache for each first kernel ({!Cache}) that holds
   the [kept_subs] most recently made, so that none grows with the calls a
   program makes and a lookup reads few keys. *)
let kept_subs = 64

(* The submission of [c] on [d]: the one of its key, made at its first
   use, or one of its own where it is not kept. *)
let submission dv (c : Launch.call) =
  if not c.kept then Sub.make dv.rig (Launch.parts dv.image c)
  else
    let cell = dv.subs.(c.launches.(0).kernel) in
    match Cache.find_by Launch.matches cell c with
    | Some s -> s
    | None ->
        Cache.keep ~count:kept_subs cell (Launch.key c)
          (Sub.make dv.rig (Launch.parts dv.image c))

(* Binds [c]'s stand-ins to the device's workspace and tickets of [c]'s
   bytes, each taken once: past [kept] bytes, a call's own, which it
   answers. *)
let bind dv (c : Launch.call) =
  let bs = c.buffers in
  let w = ref Launch.workspace and t = ref Launch.tickets in
  for i = 0 to Array.length bs - 1 do
    if bs.(i) == Launch.workspace then begin
      if !w == Launch.workspace then w := workspace dv c.workspace;
      bs.(i) <- !w
    end
    else if bs.(i) == Launch.tickets then begin
      if !t == Launch.tickets then t := tickets dv c.tickets;
      bs.(i) <- !t
    end
  done;
  let own b need stand = if b != stand && need > kept then [ b ] else [] in
  own !w c.workspace Launch.workspace @ own !t c.tickets Launch.tickets

(* Submits [c]'s submission with its launches' values, then frees the
   workspace and tickets of its own, which return once that work is
   done. *)
let issue_call dv (c : Launch.call) =
  let s = submission dv c in
  let own = bind dv c in
  ignore (Rig.submit s ~buffers:c.buffers ~args:(Launch.args c));
  List.iter (fun b -> ignore (Rig.Buffer.free b)) own

(* A call of no launch, a routine's of no element, has no work. *)
let rec issue_list dv = function
  | [] -> ()
  | (c : Launch.call) :: cs ->
      if Array.length c.launches > 0 then issue_call dv c;
      issue_list dv cs

(* The door's work of a plan's calls, in order: each one submission, which
   rig orders by the buffers they share. The buffers the plan made for its
   work then return once that work is done. *)
let issue_plan (dv, cs) =
  issue_list dv cs;
  List.iter
    (fun (c : Launch.call) ->
      List.iter (fun b -> ignore (Rig.Buffer.free b)) c.frees)
    cs

(* The arrays a contraction reads: [a], [b], then [init], the segments'
   ids and the scales where given. *)
let reads ~init ~segments (oa : Nx_kernel.operand) (ob : Nx_kernel.operand) =
  let scale (o : Nx_kernel.operand) =
    match o.scale with
    | None -> []
    | Some (Exponent e) -> [ A.Any e ]
    | Some (Value v) -> [ A.Any v ]
  in
  let ids =
    match (segments : _ Nx_kernel.segments option) with
    | None -> []
    | Some (Rows r) -> [ A.Any r.ids ]
    | Some (Contracting g) -> [ A.Any g.ids ]
  in
  Iarray.of_list
    (oa.array :: ob.array
     :: Option.to_list (Option.map (fun i -> A.Any i) init)
    @ ids @ scale oa @ scale ob)

let nothing () = ()
let dead (A.Any x) = Option.is_some (Rig.Buffer.dead (A.buffer x))

let rec any_dead xs i =
  i < Iarray.length xs && (dead (Iarray.get xs i) || any_dead xs (i + 1))

(* A call on [d]: [plan] of its device, its calls submitted through the door,
   claiming [written] and [read]. The door refuses a dead buffer before the plan
   reads its address. *)
let run d ~written ~read plan =
  match device d with
  | None -> A.Declined
  | Some dv -> (
      if any_dead written 0 || any_dead read 0 then
        A.door ~written ~read nothing ()
      else
        match plan dv with
        | Error answer -> answer
        | Ok [] -> A.door ~written ~read nothing ()
        | Ok cs -> A.door ~written ~read issue_plan (dv, cs))

(* Contractions *)

let contract ~batch ~contracting ~segments ~acc ~dst ~init
    (oa : Nx_kernel.operand) (ob : Nx_kernel.operand) =
  run (A.device dst) ~written:[| A.Any dst |]
    ~read:(reads ~init ~segments oa ob) (fun _ ->
      Contract.plan ~batch ~contracting ~segments ~acc ~dst:(A.Any dst)
        ~init:(Option.map (fun i -> A.Any i) init)
        oa ob)

let contract_wide_k = Contract.set_wide_k

(* Loops *)

(* The arrays a loop reads: its loads' arrays, then a carry. *)
let load_arrays ?carry (loads : Nx_kernel.load iarray) =
  let n = Iarray.length loads in
  let array i =
    match Iarray.get loads i with
    | Nx_kernel.Plain x -> A.Any x
    | Padded { x; _ } -> A.Any x
  in
  match carry with
  | None -> Iarray.init n array
  | Some c -> Iarray.init (n + 1) (fun i -> if i < n then array i else c)

(* The device of a loop, its first destination's. *)
let on dsts =
  let (A.Any y) = Iarray.get dsts 0 in
  A.device y

let map p ~dsts loads =
  run (on dsts) ~written:dsts ~read:(load_arrays loads) (fun _ ->
      Loop.map p ~dsts loads)

(* The program of a reduction's value of no term into [dsts], [rs]'s
   destinations in order: [+0] for a sum, [1] for a product, [-∞] for a
   Logsumexp and NaN for Moments, each in its output's carrier, cast. *)
let identities (p : Nx_kernel.Prog.t) rs (dsts : A.any iarray) =
  let nodes = ref [] and outs = ref [] and at = ref 0 in
  let push n =
    nodes := n :: !nodes;
    List.length !nodes - 1
  in
  Iarray.iter
    (fun ((r : Nx_kernel.reduction), k) ->
      let (D.Any c) =
        Nx_kernel.carrier (Nx_kernel.Prog.dtype p (Iarray.get p.outs k))
      in
      let value =
        match r with
        | Monoid Prod -> D.one c
        | Logsumexp -> D.of_float c Float.neg_infinity
        | Moments -> D.of_float c Float.nan
        | Monoid _ | Arg _ -> D.zero c
      in
      let const =
        push (Nx_kernel.Prog.Const (D.Any c, Nx_kernel.Prog.bits c value))
      in
      for _ = 1 to Nx_kernel.width r do
        let (A.Any y) = Iarray.get dsts !at in
        let n = push (Nx_kernel.Prog.Op1 (Cast, D.Any (A.dtype y), const)) in
        outs := n :: !outs;
        incr at
      done)
    rs;
  Nx_kernel.Prog.v ~ins:[||]
    (Iarray.of_list (List.rev !nodes))
    ~outs:(Iarray.of_list (List.rev !outs))

let reduce p ~shape ~axes rs ~dsts loads =
  let empty = Iarray.exists (fun d -> d = 0) in
  let (A.Any y) = Iarray.get dsts 0 in
  run (on dsts) ~written:dsts ~read:(load_arrays loads) (fun _ ->
      (* No term: each destination element takes the identity. *)
      if empty shape && not (empty (A.Layout.shape (A.layout y))) then
        Loop.map (identities p rs dsts) ~dsts [||]
      else Loop.reduce p ~shape ~axes rs ~dsts loads)

let scan ?carry p ~axis rk ~dsts loads =
  run (on dsts) ~written:dsts ~read:(load_arrays ?carry loads) (fun _ ->
      Loop.scan ?carry p ~axis rk ~dsts loads)

(* Moves: gathers, scatters, assemblies and folds, each one call of {!Moves}
   through the door. *)

let gather ~axis ~dst idx x =
  run (A.device dst) ~written:[| A.Any dst |] ~read:[| A.Any idx; A.Any x |]
    (fun _ -> Moves.gather ~axis ~dst idx x)

let gather_ranges ~dst ~starts ~ends x =
  run (A.device dst) ~written:[| A.Any dst |]
    ~read:[| A.Any starts; A.Any ends; A.Any x |] (fun _ ->
      Moves.gather_ranges ~dst ~starts ~ends x)

let scatter c ~unique ~axis ~dst ~into idx u =
  run (A.device dst) ~written:[| A.Any dst |]
    ~read:[| A.Any into; A.Any idx; A.Any u |] (fun _ ->
      Moves.scatter c ~unique ~axis ~dst ~into idx u)

let assemble ~fill ~dst pieces =
  run (A.device dst) ~written:[| A.Any dst |]
    ~read:(Iarray.map (fun (_, x) -> A.Any x) pieces)
    (fun _ -> Moves.assemble ~fill ~dst pieces)

let fold p ~dst x =
  run (A.device dst) ~written:[| A.Any dst |] ~read:[| A.Any x |] (fun _ ->
      Moves.fold p ~dst x)

(* Sorts and numberings *)

let sort ~axis ~descending ~values ~positions x =
  run (A.device values) ~written:[| A.Any values; A.Any positions |]
    ~read:[| A.Any x |] (fun _ ->
      Sort.sort ~axis ~descending ~values ~positions x)

let unique ~ids ~first ~counts ~count keys =
  run (A.device ids)
    ~written:[| A.Any ids; A.Any first; A.Any counts; A.Any count |]
    ~read:[| A.Any keys |] (fun _ ->
      Sort.unique ~ids ~first ~counts ~count keys)

(* Transforms *)

(* [plan] of [dst]'s device's plans of lines through the door, reading [x] and
   writing [dst]. *)
let transformed ~dst x plan =
  run (A.device dst) ~written:[| A.Any dst |] ~read:[| A.Any x |] (fun dv ->
      plan dv.fft)

let c2c direction ~axes ~dst x =
  transformed ~dst x (fun c -> Fft.c2c c direction ~axes ~dst x)

(* The program that stores +0 into a complex [dst]. *)
let zero (type s) (dst : (Complex.t, s) A.t) =
  let dt = A.dtype dst in
  Nx_kernel.Prog.v ~ins:[||]
    (Iarray.of_list
       [ Nx_kernel.Prog.Const (D.Any dt, Nx_kernel.Prog.bits dt (D.zero dt)) ])
    ~outs:(Iarray.of_list [ 0 ])

let r2c ~axes ~dst x =
  let last = Iarray.get axes (Iarray.length axes - 1) in
  transformed ~dst x (fun c ->
      (* A line of no point: one bin of +0. *)
      if A.Layout.dim (A.layout x) last = 0 then
        Loop.map (zero dst) ~dsts:[| A.Any dst |] [||]
      else Fft.r2c c ~axes ~dst x)

let c2r ~axes ~dst x = transformed ~dst x (fun c -> Fft.c2r c ~axes ~dst x)

(* Matrix routines *)

let cholesky t ~dst a =
  run (A.device a) ~written:[| A.Any dst |] ~read:[| A.Any a |] (fun _ ->
      Factor.cholesky t ~dst:(A.Any dst) (A.Any a))

let lu ~lu ~pivots ~perm a =
  run (A.device a) ~written:[| A.Any lu; A.Any pivots; A.Any perm |]
    ~read:[| A.Any a |] (fun _ ->
      Factor.lu ~lu:(A.Any lu) ~pivots:(A.Any pivots) ~perm:(A.Any perm)
        (A.Any a))

let qr ~q ~r a =
  run (A.device a) ~written:[| A.Any q; A.Any r |] ~read:[| A.Any a |] (fun _ ->
      Factor.qr ~q:(A.Any q) ~r:(A.Any r) (A.Any a))

let svd ~s ?vectors a =
  let vectors = Option.map (fun (~u, ~vh) -> (A.Any u, A.Any vh)) vectors in
  let written : A.any iarray =
    match vectors with
    | None -> [| A.Any s |]
    | Some (u, vh) -> [| A.Any s; u; vh |]
  in
  run (A.device a) ~written ~read:[| A.Any a |] (fun _ ->
      Spectral.svd ~s:(A.Any s) ?vectors (A.Any a))

(* [routine] of [a]'s eigenvalues [w] and, where given, its vectors [v]. *)
let eigen routine w v a =
  let v = Option.map (fun v -> A.Any v) v in
  let written : A.any iarray =
    match v with None -> [| A.Any w |] | Some v -> [| A.Any w; v |]
  in
  run (A.device a) ~written ~read:[| A.Any a |] (fun _ ->
      routine ~w:(A.Any w) ?v (A.Any a))

let eigh ~w ?v a = eigen Spectral.eigh w v a
let eig ~w ?v a = eigen Spectral.eig w v a

let solve_triangular t ~adjoint ~unit_diagonal ~dst a b =
  run (A.device a) ~written:[| A.Any dst |] ~read:[| A.Any a; A.Any b |]
    (fun _ ->
      Factor.solve_triangular t ~adjoint ~unit_diagonal ~dst:(A.Any dst)
        (A.Any a) (A.Any b))

(* Attention *)

let attention p ~scale ~o ~lse ?lengths ?starts q kv loads =
  let given x = Option.to_list (Option.map (fun x -> A.Any x) x) in
  let kv_arrays =
    match (kv : _ Nx_kernel.kv) with
    | Dense { k; v } -> [ A.Any k; A.Any v ]
    | Paged { k; v; table; rows } ->
        A.Any k :: A.Any v :: A.Any table :: given rows
  in
  let read =
    (A.Any q :: kv_arrays) @ given lengths @ given starts @ Iarray.to_list loads
  in
  run (A.device q) ~written:[| A.Any o; A.Any lse |] ~read:(Iarray.of_list read)
    (fun _ -> Attention.attention p ~scale ~o ~lse ?lengths ?starts q kv loads)

let numbering_words = Sort.set_run_words
let numbering_direct = Sort.set_direct_rows
let attention_bits = Attention.set_bits_most
let bound_iterations = Spectral.bound_iterations
