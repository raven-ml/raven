(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Common
open Hugin_float_text

type length = Page of float | Panels of float
type t = { width : length; height : length }

let points = function Page l | Panels l -> l

let make fn width height =
  let w = points width and h = points height in
  if not (is_pos w && is_pos h) then
    err fn "%a × %a is not finite and positive" Float_print.pp w Float_print.pp
      h;
  { width; height }

let v ~width ~height = make "Size.v" width height
let figure w h = make "Size.figure" (Page w) (Page h)
let panels w h = make "Size.panels" (Panels w) (Panels h)
let mm l = l *. 72. /. 25.4
let dpi d = d /. 72.

let equal_length l l' =
  match (l, l') with
  | Page a, Page b | Panels a, Panels b -> Float.equal a b
  | Page _, Panels _ | Panels _, Page _ -> false

let equal s s' =
  equal_length s.width s'.width && equal_length s.height s'.height

let pp ppf s =
  let w = points s.width and h = points s.height in
  let both k =
    Format.fprintf ppf "%s %a × %a pt" k Float_print.pp w Float_print.pp h
  in
  match (s.width, s.height) with
  | Page _, Page _ -> both "figure"
  | Panels _, Panels _ -> both "panels"
  | _ ->
      let pp_length ppf l =
        Format.fprintf ppf "%s %a"
          (match l with Page _ -> "page" | Panels _ -> "panels")
          Float_print.pp (points l)
      in
      Format.fprintf ppf "%a × %a pt" pp_length s.width pp_length s.height
