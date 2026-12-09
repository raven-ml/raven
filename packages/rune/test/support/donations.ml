(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module T = Nx.Ptree

let owned x = Rune.jit T.(tensor @-> returns tensor) Nx.copy x

(* A loop's final carry that takes the memory of a donated argument it does
   not read is computed there, or, of four bits, which the loop holds
   unpacked, stored there packed: either way the undonated call's values,
   and a float carry holds no storage beside the argument. A read of the
   argument's memory where the host computes on the device, unlike a
   {!Nx.Repr.array} of it, leaves it unshared, so that it can still be
   donated. *)
let carry (module S : Nx.Devices) =
  let s = T.(pair tensor tensor @-> returns tensor) in
  let scan step init xs =
    fst (Rune.scan T.tensor T.tensor T.unit step ~init xs)
  in
  let place x = Nx.place S.on x in
  let xs =
    place (Nx.Rng.normal ~key:(Nx.Rng.key 4) Nx.float32 [| 4; 64; 64 |])
  in
  let rig =
    let a = Option.get (Nx.Repr.array ~by:"test" xs) in
    Rig.Buffer.device (Nx_array.buffer a)
  in
  let memory y = Nx.Repr.read ~by:"test" y Nx_array.buffer in
  let buffer_t =
    Testable.make
      ~pp:(fun ppf b -> Format.fprintf ppf "at %d" (Rig.Buffer.offset b))
      ~equal:Rig.Buffer.overlaps
  in
  (* [g] over [w] donated, checked to lie in [w]'s memory where the host
     computes on the device. *)
  let in_place ~msg g w =
    let before = if Rig.runs_on_host rig then Some (memory w) else None in
    let y = g (Nx.donate w) in
    Option.iter (fun b -> equal ~msg buffer_t b (memory y)) before;
    y
  in
  let host x = Nx.to_array (Nx.place Nx.Host.on x) in
  let f (xs, _) =
    let step c x = (Nx.add (Nx.mul_s c 0.5) x, ()) in
    scan step (Nx.zeros_like (Nx.get [ 0 ] xs)) xs
  in
  let w () =
    owned (place (Nx.Rng.normal ~key:(Nx.Rng.key 5) Nx.float32 [| 64; 64 |]))
  in
  let on_rig (r, b) = if Rig.equal r rig then b else 0 in
  Compiled.here ~on:rig ();
  let footprint x =
    List.fold_left (fun n p -> n + on_rig p) 0 (Rune.footprint s f x)
  in
  let bytes = Rig.allocation rig (4 * 64 * 64) in
  at_most ~msg:"the float carry's footprint" Testable.int
    ~than:(footprint (xs, w ()) - bytes)
    (footprint (xs, Nx.donate (w ())));
  let g = Rune.jit s f in
  let expected = host (g (xs, w ())) in
  let y =
    in_place ~msg:"the float carry: in place" (fun w -> g (xs, w)) (w ())
  in
  equal ~msg:"the float carry" Testable.(array float_exact) expected (host y);
  let i4 = Nx.int4 in
  let ys = Nx.cast i4 (Nx.mul_s (Nx.ones Nx.int32 [| 4; 64; 64 |]) 3l) in
  let ys = place ys in
  let f (ys, _) =
    scan (fun c y -> (Nx.maximum c y, ())) (Nx.zeros_like (Nx.get [ 0 ] ys)) ys
  in
  let w () = owned (place (Nx.cast i4 (Nx.ones Nx.int32 [| 64; 64 |]))) in
  let g = Rune.jit T.(pair tensor tensor @-> returns tensor) f in
  let expected = host (g (ys, w ())) in
  let y =
    in_place ~msg:"the four-bit carry: in place" (fun w -> g (ys, w)) (w ())
  in
  equal ~msg:"the four-bit carry" Testable.(array int) expected (host y)

(* Two programs, one state *)

(* A decoder's step over a cache: a pool of keys, one of values, [slots] rows of
   [width], and each lane's count of tokens. [lanes] lanes of one token and one
   lane of [chunk] tokens are two keys of one compiled function, so two
   programs, as an engine's decode and prefill are. Each token writes a row of
   each pool at its slot, adds to its lane's count, and reads its slot back and
   the whole values pool. Small integers keep every sum exact, so that any
   association gives eager's bits. *)
let slots = 256
let width = 16
let lanes = 8
let chunk = 16

let step ((k, v, n), (tokens, at, lane)) =
  let b = Nx.dim 0 tokens and t = Nx.dim 1 tokens in
  let count = b * t in
  let rows x =
    Nx.broadcast_to [| count; width |] (Nx.reshape [| count; 1 |] x)
  in
  let token = Nx.cast Nx.float32 tokens in
  let k = Nx.scatter ~axis:0 (rows at) (rows token) k in
  let v =
    Nx.scatter ~axis:0 (rows at) (rows (Nx.sub_s (Nx.mul_s token 2.) 1.)) v
  in
  let added = Nx.add_s (Nx.zeros_like lane) (Int64.of_int t) in
  let n = Nx.scatter ~combine:Add ~axis:0 lane added n in
  let flat = Nx.reshape [| count |] at in
  let read = Nx.mul (Nx.take ~axis:0 flat k) (Nx.take ~axis:0 flat v) in
  let out = Nx.add (Nx.sum ~axes:[ 1 ] read) (Nx.sum v) in
  ((k, v, n), Nx.reshape [| b; t |] out)

(* A call: [lane] [None] for every lane's token, [Some l] for lane [l]'s chunk;
   a token and a slot per position. *)
type call = { lane : int option; tokens : int array; at : int array }

let pp_call ppf c =
  let ints ppf a =
    Format.pp_print_list
      ~pp_sep:(fun ppf () -> Format.pp_print_char ppf ',')
      Format.pp_print_int ppf (Array.to_list a)
  in
  (match c.lane with
  | None -> Format.fprintf ppf "decode"
  | Some l -> Format.fprintf ppf "prefill %d" l);
  Format.fprintf ppf " tokens %a at %a" ints c.tokens ints c.at

let call_gen lane n =
  let open Gen in
  let ints hi = array ~size:(constant n) (int_range 0 hi) in
  with_pp pp_call
    (let+ lane = lane and+ tokens = ints 49 and+ at = ints (slots - 1) in
     { lane; tokens; at })

let decode_gen = call_gen (Gen.constant None) lanes

let prefill_gen =
  call_gen (Gen.map Option.some (Gen.int_range 0 (lanes - 1))) chunk

(* The call's arguments on the host. *)
let inputs c =
  let b, t = if c.lane = None then (lanes, 1) else (1, chunk) in
  let lane =
    match c.lane with
    | None -> Array.init lanes Int64.of_int
    | Some l -> [| Int64.of_int l |]
  in
  ( Nx.create Nx.int32 [| b; t |] (Array.map Int32.of_int c.tokens),
    Nx.create Nx.int64 [| b; t |] (Array.map Int64.of_int c.at),
    Nx.create Nx.int64 [| b |] lane )

(* The cache a seed starts from, on the host. *)
let start seed =
  let pool f = Nx.init Nx.float32 [| slots; width |] f in
  ( pool (fun i -> Float.of_int (((i.(0) * 7) + (i.(1) * 3) + seed) mod 11)),
    pool (fun i -> Float.of_int (((i.(0) * 5) + i.(1) + seed) mod 13)),
    Nx.init Nx.int64 [| lanes |] (fun i -> Int64.of_int (i.(0) + seed)) )

(* What a call shows: its result and the cache after it, the leaves not left in
   their memory, the bytes it copied, those it allocated past its fresh result,
   and the calls of the step evaluated instead of compiled. *)
type seen = {
  out : Witness.codes;
  cache : Witness.codes list;
  moved : string list;
  copied : int;
  excess : int;
  evaluated : int;
}

(* The cache prints as a digest of each leaf's codes: its pools have 4,096
   elements each. *)
let seen_t =
  let codes = Testable.list Witness.codes_t in
  let digest c = Digest.to_hex (Digest.string (Marshal.to_string c [])) in
  let pp ppf s =
    Format.fprintf ppf
      "@[<v>out %a@,cache %s@,moved [%s]@,copied %d@,excess %d@,evaluated %d@]"
      (Testable.pp Witness.codes_t)
      s.out
      (String.concat " "
         (List.map (fun c -> String.sub (digest c) 0 8) s.cache))
      (String.concat "; " s.moved)
      s.copied s.excess s.evaluated
  in
  Testable.make ~pp ~equal:(fun a b ->
      Testable.equal Witness.codes_t a.out b.out
      && Testable.equal codes a.cache b.cache
      && a.moved = b.moved && a.copied = b.copied && a.excess = b.excess
      && a.evaluated = b.evaluated)

let leaves (k, v, n) = [ Witness.codes k; Witness.codes v; Witness.codes n ]

(* The reference: the step applied eagerly on the host. *)
type model = {
  mutable held :
    Nx.host Nx.float32_t * Nx.host Nx.float32_t * Nx.host Nx.int64_t;
}

let model_call m c =
  let cache, out = step (m.held, inputs c) in
  m.held <- cache;
  {
    out = Witness.codes out;
    cache = leaves cache;
    moved = [];
    copied = 0;
    excess = 0;
    evaluated = 0;
  }

(* The system: [machine s] compiles the step on [s] and is a function from a
   seed to a cache there, which each call donates. Each such cache first runs
   both programs once, uncounted, on a cache of its own, so that every counted
   call finds its programs compiled and their storage held. *)
let machine (module S : Nx.Devices) =
  let device =
    match Nx.Devices.to_list S.v with
    | [ d ] -> d
    | _ -> invalid_arg "Donations.programs: a set of one device"
  in
  Compiled.here ~on:device ();
  let cache = T.(triple tensor tensor tensor) in
  let g =
    Rune.jit
      T.(
        pair cache (triple tensor tensor tensor) @-> returns (pair cache tensor))
      step
  in
  let place (k, v, n) =
    (owned (Nx.place S.on k), owned (Nx.place S.on v), owned (Nx.place S.on n))
  in
  let args c =
    let tokens, at, lane = inputs c in
    (Nx.place S.on tokens, Nx.place S.on at, Nx.place S.on lane)
  in
  let address x = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  (* Each leaf's memory, where reading it leaves it unshared. *)
  let readable = Rig.runs_on_host device in
  let addresses (k, v, n) =
    if readable then [ address k; address v; address n ] else []
  in
  (* The most bytes [device] held while [f] ran beyond those it held before.
     Four rounds of collection first return what is unreachable to the device
     and empty its cache, a chain of finalisers freeing its memory one round
     late, so that a fresh allocation finds nothing to reuse and shows. *)
  let peak f =
    for _ = 1 to 4 do
      Gc.full_major ();
      ignore (Rig.Buffer.create device 0);
      Rig.free_cache device
    done;
    let before = Rig.allocated device in
    let y, events = Rig.Profile.take f in
    let top m = function
      | Rig.Profile.Allocation { device = d; allocated; _ }
        when Rig.equal d device ->
          Int.max m allocated
      | _ -> m
    in
    let copies n = function
      | Rig.Profile.Copy { bytes; _ } -> n + bytes
      | _ -> n
    in
    ( y,
      List.fold_left top before events - before,
      List.fold_left copies 0 events )
  in
  let warm =
    { lane = None; tokens = Array.make lanes 0; at = Array.make lanes 0 }
  in
  let warm' =
    { lane = Some 0; tokens = Array.make chunk 0; at = Array.make chunk 0 }
  in
  fun seed ->
    ignore (g (T.donate cache (place (start 0)), args warm));
    ignore (g (T.donate cache (place (start 0)), args warm'));
    let state = ref (place (start seed)) in
    fun c ->
      let x = args c in
      let before = !state in
      let at = addresses before in
      let evaluations = Rune.evaluations () in
      let ((k', v', n'), out), grew, copied =
        peak (fun () -> g (T.donate cache before, x))
      in
      let evaluated = Rune.evaluations () - evaluations in
      state := (k', v', n');
      let fresh = Rig.allocation device (4 * Array.length c.tokens) in
      let after = addresses (k', v', n') in
      let moved =
        List.filteri
          (fun i _ ->
            readable
            && not (Rig.Buffer.overlaps (List.nth at i) (List.nth after i)))
          [ "keys"; "values"; "counts" ]
      in
      {
        out = Witness.codes out;
        cache = leaves (k', v', n');
        moved;
        copied;
        excess = Int.max 0 (grew - fresh);
        evaluated;
      }

let programs ?(count = 10) name devices =
  let machine = lazy (machine (devices ())) in
  let cache = abstract "cache" in
  let calls name gen =
    command name
      (gen @-> cache ^-> returns seen_t)
      (fun c m -> model_call m c)
      (fun c f -> f c)
  in
  stateful ~count ~steps:12 name
    [
      command "start"
        (Gen.int_range 0 10 @-> makes cache)
        (fun seed -> { held = start seed })
        (fun seed -> Lazy.force machine seed);
      calls "decode" decode_gen;
      calls "prefill" prefill_gen;
    ]
