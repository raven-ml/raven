(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module R = Nx_rng_support

(* [f ()], on [set], computed with no call evaluated, read back on the host. *)
let compiled set f =
  Compiled.set set;
  let before = Rune.evaluations () in
  let y = f () in
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  Nx.place Nx.Host.on y

(* A draw from a host key and host arguments compiled with its key at [whole]
   and each argument at [cut] of its rank. A draw given to a field is compiled
   once: its calls run that one compiled function. *)
let at whole cut =
  let set = Nx.Placement.devices whole in
  let key k = Nx.Rng.place whole k in
  let on x = Nx.place (cut (Array.length (Nx.shape x))) x in
  R.
    {
      run0 =
        (fun { f0 } ->
          let g = Rune.jit Nx.Ptree.(Nx.Rng.ptree @-> returns tensor) f0 in
          fun k -> compiled set (fun () -> g (key k)));
      run1 =
        (fun { f1 } ->
          let g =
            Rune.jit Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> returns tensor) f1
          in
          fun k x -> compiled set (fun () -> g (key k) (on x)));
      run2 =
        (fun { f2 } ->
          let g =
            Rune.jit
              Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> tensor @-> returns tensor)
              f2
          in
          fun k x y -> compiled set (fun () -> g (key k) (on x) (on y)));
    }

let law (module S : Nx.Devices) ~dtypes ~shapes k =
  R.law (at S.on (fun _ -> S.on)) ~dtypes ~shapes k

let mask_agrees (module S : Nx.Devices) =
  Compiled.set S.v;
  let x = Nx.create Nx.float32 [| 64; 64 |] (Array.init 4096 Float.of_int) in
  let f k x =
    let p = Nx.full_like x 0.9 in
    let m = Nx.cast Nx.float32 (Nx.Rng.bernoulli ~key:k p) in
    Nx.add (Nx.mul x m) (Nx.sum ~axes:[ 0 ] ~keepdims:true m)
  in
  let g = Rune.jit Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> returns tensor) f in
  let k = Nx.Rng.key 5 in
  let y = Nx.place Nx.Host.on (g (Nx.Rng.place S.on k) (Nx.place S.on x)) in
  let bits a = Array.map Int32.bits_of_float (Nx.to_array a) in
  bits (f k x) = bits y

type returned = Directly | Reshaped | Copied

let mask_returned (module S : Nx.Devices) rig how =
  Compiled.set S.v;
  (* A draw of a whole number of the device's least granules: a smaller one
     could go and leave the footprint as it is. Two at least, since the sum the
     program stores in its place, a row of [n] floats, takes one granule where a
     granule holds the row, as 64 KiB do through NVIDIA's kernel driver. *)
  let granule = snd (List.hd (Rig.granules rig)) in
  let rec side n =
    if n * n mod granule = 0 && n * n > granule then n else side (2 * n)
  in
  let n = side 64 in
  let x = Nx.create Nx.float32 [| n; n |] (Array.init (n * n) Float.of_int) in
  let read ?(drawn = true) (k, x) =
    let m =
      if drawn then
        Nx.cast Nx.float32 (Nx.Rng.bernoulli ~key:k (Nx.full_like x 0.9))
      else Nx.full_like x 1.
    in
    (Nx.add (Nx.mul x m) (Nx.sum ~axes:[ 0 ] ~keepdims:true m), m)
  in
  let returned m =
    match how with
    | Directly -> m
    | Reshaped -> Nx.reshape [| n * n |] m
    | Copied -> Nx.copy m
  in
  let args = (Nx.Rng.place S.on (Nx.Rng.key 5), Nx.place S.on x) in
  let arg = Nx.Ptree.(pair Nx.Rng.ptree tensor) in
  let on_rig fp =
    List.fold_left (fun n (r, b) -> if Rig.equal r rig then n + b else n) 0 fp
  in
  let alone ?drawn () =
    Rune.footprint
      Nx.Ptree.(arg @-> returns tensor)
      (fun a -> fst (read ?drawn a))
      args
  in
  let both =
    Rune.footprint
      Nx.Ptree.(arg @-> returns (pair tensor tensor))
      (fun a ->
        let y, m = read a in
        (y, returned m))
      args
  in
  (* The draw is stored nowhere: its readers compute it, the program holding
     less beyond a constant in its place than the draw's booleans, and
     returned it takes its result's storage alone. *)
  let result = Rig.allocation rig (4 * n * n) in
  Windtrap.less ~msg:"the footprint computing the draw" Windtrap.int
    ~than:(on_rig (alone ~drawn:false ()) + Rig.allocation rig (n * n))
    (on_rig (alone ()));
  Windtrap.at_most ~msg:"the footprint returning the draw" Windtrap.int
    ~than:(on_rig (alone ()) + result)
    (on_rig both)

let mask_passed (module S : Nx.Devices) rig =
  Compiled.set S.v;
  let f32 = Nx.float32 in
  let x = Nx.create f32 [| 64; 64 |] (Array.init 4096 Float.of_int) in
  let z =
    Nx.create f32 [| 64; 64 |]
      (Array.init 4096 (fun i -> Float.of_int (i mod 7)))
  in
  let square m = Nx.mul m m in
  let rows m =
    snd
      (Rune.scan Nx.Ptree.unit Nx.Ptree.tensor Nx.Ptree.tensor
         (fun () r -> ((), Nx.mul_s r 2.))
         ~init:() m)
  in
  let twice d m = Nx.mul (Nx.mul_s d 2.) m in
  let steps m =
    Nx.place (Nx.placement m) (Nx.create f32 [| 3 |] [| 1.; 2.; 3. |])
  in
  let captured =
    [
      ( "a scan's captures",
        fun m ->
          fst
            (Rune.scan Nx.Ptree.tensor Nx.Ptree.tensor Nx.Ptree.unit
               (fun c r -> (Nx.add (Nx.mul_s c 0.5) (Nx.mul m r), ()))
               ~init:(Nx.zeros_like m) (steps m)) );
    ]
  in
  let constructs () =
    [
      ("a remat", Rune.remat Nx.Ptree.(tensor @-> returns tensor) square);
      ( "a custom_vjp",
        Rune.custom_vjp Nx.Ptree.tensor Nx.Ptree.tensor (fun m ->
            (square m, fun g -> twice g m)) );
      ( "a custom_jvp",
        Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.tensor (fun m ->
            (square m, fun d -> twice d m)) );
      ( "a custom_transpose",
        Rune.custom_transpose Nx.Ptree.tensor Nx.Ptree.tensor
          (fun v -> Nx.mul_s v 2.)
          ~transpose:(fun w -> Nx.mul_s w 2.) );
      ("a scan's rows", rows);
      ("a scan's rows 8 bytes apart", fun m -> rows (Nx.reshape [| 2048; 2 |] m));
      ( "a switch's captures",
        fun m ->
          let i = Nx.cast Nx.int32 (Nx.greater_s (Nx.sum m) 1e30) in
          Rune.switch Nx.Ptree.tensor i
            [ (fun () -> Nx.mul_s m 3.); (fun () -> Nx.add_s m 1.) ] );
      ( "a differentiated remat",
        let s = Nx.Ptree.(pair tensor tensor @-> returns tensor) in
        fun m ->
          Rune.grad Nx.Ptree.tensor
            (fun v ->
              Nx.sum (Rune.remat s (fun (a, b) -> Nx.mul (Nx.sin a) b) (v, m)))
            m );
    ]
    @ captured
  in
  let k = Nx.Rng.key 5 in
  let args = (Nx.Rng.place S.on k, (Nx.place S.on x, Nx.place S.on z)) in
  let s =
    Nx.Ptree.(
      pair Nx.Rng.ptree (pair tensor tensor) @-> returns (pair tensor tensor))
  in
  let on_rig fp =
    List.fold_left (fun n (r, b) -> if Rig.equal r rig then n + b else n) 0 fp
  in
  let over c ~mask (k, (x, z)) =
    let m = Nx.cast f32 (Nx.Rng.bernoulli ~key:k (Nx.full_like x 0.9)) in
    let y = Nx.add (Nx.mul x m) (Nx.sum ~axes:[ 0 ] ~keepdims:true m) in
    (y, c (if mask then m else z))
  in
  let bits a =
    Array.map Int32.bits_of_float (Nx.to_array (Nx.place Nx.Host.on a))
  in
  (* The draw stored once, for the construct, a byte an element: the
     argument's program stores nothing in its place. *)
  let stored = Rig.allocation rig 4096 in
  List.iteri
    (fun i (name, c) ->
      let f = over c ~mask:true in
      let eager = snd (List.nth (constructs ()) i) in
      let ey, er = over eager ~mask:true (k, (x, z)) in
      let y, r = Rune.jit s f args in
      equal ~msg:(name ^ ": the product") (array int32) (bits ey) (bits y);
      equal ~msg:name (array int32) (bits er) (bits r);
      at_most ~msg:(name ^ ": the footprint") int
        ~than:(on_rig (Rune.footprint s (over c ~mask:false) args) + stored)
        (on_rig (Rune.footprint s f args)))
    (constructs ())
