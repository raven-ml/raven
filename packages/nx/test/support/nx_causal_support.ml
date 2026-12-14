(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

type case = {
  b : int;
  h : int;
  tq : int;
  tk : int;
  d : int;
  lengths : int array option;  (* One of each of the [b] batches. *)
  dtype : int;
  seed : int;
}

let pp ppf c =
  Format.fprintf ppf "b%d h%d %dx%d d%d dtype %d seed %d%s" c.b c.h c.tq c.tk
    c.d c.dtype c.seed
    (match c.lengths with
    | None -> ""
    | Some l ->
        " lengths "
        ^ String.concat " " (Array.to_list (Array.map string_of_int l)))

(* Keys within a block of 64, past one, and past several. *)
let cases =
  let open Gen in
  with_pp pp
    (let* b = int_range 1 3 in
     let* h = int_range 1 4 in
     let* tk =
       frequency
         [ (2, int_range 1 63); (3, int_range 64 200); (1, int_range 201 600) ]
     in
     let* tq = frequency [ (1, constant tk); (1, int_range 1 tk) ] in
     let* d = map (( * ) 8) (int_range 1 9) in
     let* lengths =
       frequency
         [
           (1, constant None);
           (1, map Option.some (array ~size:(constant b) (int_range 0 tk)));
         ]
     in
     let+ dtype = int_range 0 3 and+ seed = int_range 0 1_000_000 in
     { b; h; tq; tk; d; lengths; dtype; seed })

module Make (S : Nx.Devices) = struct
  let on x = Nx.place (Nx.Placement.on S.v) x

  let bits x =
    Array.map Int64.bits_of_float
      (Nx.to_array (Nx.place Nx.Host.on (Nx.cast Nx.float64 x)))

  (* The bits of o and lse under [causal], then under the array. *)
  let both (type s a) (dt : (float, s) Nx.dtype) (acc : (float, a) Nx.dtype) c =
    let rs = Random.State.make [| c.seed |] in
    let draw t =
      let s = [| c.b; c.h; t; c.d |] in
      let n = Array.fold_left ( * ) 1 s in
      on
        (Nx.cast dt
           (Nx.create Nx.float32 s
              (Array.init n (fun _ -> Random.State.float rs 2. -. 1.))))
    in
    let q = draw c.tq and k = draw c.tk and v = draw c.tk in
    let len b = match c.lengths with None -> c.tk | Some l -> l.(b) in
    let seen =
      Nx.create Nx.bool
        [| c.b; 1; c.tq; c.tk |]
        (Array.init
           (c.b * c.tq * c.tk)
           (fun i ->
             let b = i / (c.tq * c.tk) in
             i mod c.tk <= (i / c.tk mod c.tq) + len b - c.tq))
    in
    let seen = on seen in
    let lengths =
      Option.map
        (fun l ->
          on (Nx.create Nx.int64 [| c.b |] (Array.map Int64.of_int l)))
        c.lengths
    in
    let run mask =
      let o, lse =
        Nx.attention ?lengths ~mask ~acc ~kv:(Nx.Dense { k; v }) q
      in
      (bits o, bits lse)
    in
    (run Nx.causal, run (fun _ -> seen))

  let law c =
    cover "as many keys as rows, no lengths" (c.tq = c.tk && c.lengths = None);
    cover "more keys than rows, no lengths" (c.tq < c.tk && c.lengths = None);
    cover "lengths" (c.lengths <> None);
    let (o, lse), (o', lse') =
      match c.dtype with
      | 0 -> both Nx.float16 Nx.float32 c
      | 1 -> both Nx.bfloat16 Nx.float32 c
      | 2 -> both Nx.float32 Nx.float32 c
      | _ -> both Nx.float64 Nx.float64 c
    in
    equal ~msg:"lse" (array int64) lse' lse;
    equal ~msg:"o" (array int64) o' o
end

let tests set =
  [
    prop ~count:200 "attention under causal has the bits of its mask's array"
      cases (fun c ->
        let module S = (val set () : Nx.Devices) in
        let module M = Make (S) in
        M.law c);
  ]
