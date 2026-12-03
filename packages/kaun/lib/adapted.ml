(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Prim = Nx.Prim
module Path = Nx.Ptree.Path

(* Arithmetic *)

(* [x @ mᵀ], the read [Linear.apply] makes of a matrix [m]. *)
let through m x = Nx.matmul x (Nx.transpose m)

(* The first product closes over the devices that cut [a] along its inputs. The
   second sums along the rank axis, which no device cuts, so it has no sum over
   devices to keep. *)
let update ~multiplier ~a ~b x =
  let t = Nx.mul_s (through a (Nx.cast (Nx.dtype a) x)) multiplier in
  through b t

let delta = Nx.Pattern.v "o r, r i -> o i | r"

(* [w] widened, the sum at the factors' dtype, narrowed once. *)
let merge ~multiplier ~a ~b w =
  let dt = Nx.dtype a in
  let init = Nx.cast dt w in
  Nx.cast (Nx.dtype w) (Nx.contract dt ~init delta (Nx.mul_s b multiplier) a)

(* Adapted matrices *)

type ('b, +'d) t =
  | T : {
      path : Path.t;
      w : (float, 'b, 'd) Nx.t;
      a : (float, 'c, 'd) Nx.t;
      b : (float, 'c, 'd) Nx.t;
      multiplier : float;
      dropout : (float * 'd Nx.Rng.key * int) option;
    }
      -> ('b, 'd) t

type ('v, 's, 'd) Prim.payload +=
  | Adapted : ('b, 'd) t -> (float, 'b, 'd) Prim.payload

(* nx words every refusal of an adapted matrix with this sentence. It names the
   path, so each adapted matrix has an interpretation of its own. *)
let refusal path =
  let what = match Path.to_string path with "" -> "the value" | p -> p in
  what
  ^ " is a matrix adapted by Kaun.Lora.adapted, which only Kaun.Linear.apply \
     and Kaun.Embedding.apply read; compute it with Kaun.Lora.merged, or give \
     a transformation the adapters and call Kaun.Lora.adapted in its function"

let v ~path ~multiplier ~dropout ~a ~b w =
  let owner = Prim.inert ~name:"Kaun.Lora.adapted" (refusal path) in
  Prim.traced owner (Prim.form w)
    (Adapted (T { path; w; a; b; multiplier; dropout }))

let donated ~by path why =
  let what = match Path.to_string path with "" -> "at the root" | p -> p in
  Printf.ksprintf invalid_arg "%s: the adapted matrix %s was %s" by what why

(* Only this module builds [Adapted], so the payload's constructor tells an
   adapted matrix from every other traced value. *)
let find (type b d) ~by (w : (float, b, d) Nx.t) : (b, d) t option =
  match Prim.owner w with
  | None -> None
  | Some owner -> (
      match Prim.payload owner w with
      | Some (Adapted (T h as kept)) -> (
          match Prim.dead w with
          | None -> Some kept
          | Some why -> donated ~by h.path why)
      | Some _ | None -> None)

let matrix (T h) = h.w

(* Inputs *)

(* The matrix's read and the adapter's both take the input, and a reverse pass
   takes it again after them, so an array's handle, which a read consumes, is
   copied once and no read donates the copy. *)
let input ~by x =
  if Prim.donated x && Option.is_none (Prim.owner x) then
    Prim.eval ~by (Prim.Copy x)
  else x

(* Reads *)

let term (T h) x =
  let x =
    match h.dropout with
    | None -> x
    | Some (rate, key, index) ->
        let key = Nx.Rng.fold_in key index in
        Dropout.apply ~rate ~training:true ~key x
  in
  Nx.cast (Nx.dtype h.w) (update ~multiplier:h.multiplier ~a:h.a ~b:h.b x)

let rows (T h) ids =
  let rows = Nx.mul_s (Nx.take ~axis:0 ids h.b) h.multiplier in
  Nx.cast (Nx.dtype h.w) (Nx.matmul rows h.a)

let merged (T h) w = merge ~multiplier:h.multiplier ~a:h.a ~b:h.b w
