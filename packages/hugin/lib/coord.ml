(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_float_text
module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
module Affine = Hugin_gg.Affine
open Common

type t = Cartesian of { aspect : float option; axes : bool }

let cartesian ?aspect ?(axes = true) () =
  (match aspect with
  | Some a when not (is_pos a) ->
      err "Coord.cartesian" "aspect %a is not finite and positive"
        Float_print.pp a
  | _ -> ());
  Cartesian { aspect; axes }

let axes (Cartesian { axes; _ }) = axes

let equal (Cartesian c) (Cartesian c') =
  Option.equal Float.equal c.aspect c'.aspect && Bool.equal c.axes c'.axes

let pp ppf (Cartesian { aspect; axes }) =
  Format.pp_print_string ppf "cartesian";
  Option.iter (Format.fprintf ppf " ~aspect:%a" Float_print.pp) aspect;
  if not axes then Format.pp_print_string ppf " ~axes:false"

(* A cartesian projection maps the unit square onto its box, y up. *)
type projection = Box of Box2.t

let project (Cartesian _) box = Box box

let point (Box b) x y =
  P2.v (Box2.minx b +. (x *. Box2.w b)) (Box2.miny b +. (y *. Box2.h b))

let invert (Box b) pt =
  let w = Box2.w b and h = Box2.h b in
  if w = 0. || h = 0. then None
  else Some ((P2.x pt -. Box2.minx b) /. w, (P2.y pt -. Box2.miny b) /. h)

let affine (Box b) =
  {
    Affine.xx = Box2.w b;
    yx = 0.;
    xy = 0.;
    yy = Box2.h b;
    x0 = Box2.minx b;
    y0 = Box2.miny b;
  }
