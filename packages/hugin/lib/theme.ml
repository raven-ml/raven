(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_float_text
module Color = Hugin_gg.Color
module Font = Hugin_font.Font
module Scheme = Hugin_kit.Scheme
module Locale = Hugin_kit.Locale
open Common

type t = {
  ink : Color.t;
  paper : Color.t;
  accent : Color.t;
  size : float;
  fonts : Font.t list;
  palette : Scheme.t;
  scheme : Scheme.t;
  locale : Locale.t;
}

(* Tableau 10 for white paper: each colour keeps its hue and reads at 3:1 or
   more, and neighbours stay apart for normal vision and under protanopia and
   deuteranopia. test/gen/palette.py derives it. *)
let light_palette =
  let byte n = Float.of_int (n land 0xff) /. 255. in
  let rgb n = Color.v (byte (n lsr 16)) (byte (n lsr 8)) (byte n) in
  Scheme.palette
    (Array.map rgb
       [|
         0x4e79a7;
         0xde7c09;
         0xe15759;
         0x60a09b;
         0x418837;
         0xb29100;
         0x9f6b92;
         0xd87984;
         0x936c56;
         0x9d938e;
       |])

let v ?(ink = Color.gray 0.1) ?(paper = Color.white) ?accent ?(size = 10.)
    ?(fonts =
      [ Font.regular; Font.bold; Font.italic; Font.bold_italic; Font.math ])
    ?(palette = light_palette) ?(scheme = Scheme.viridis)
    ?(locale = Locale.default) () =
  if not (is_pos size) then
    err "Theme.v" "size %a is not finite and positive" Float_print.pp size;
  (match fonts with [] -> err "Theme.v" "fonts is empty" | _ :: _ -> ());
  let accent =
    match accent with Some c -> c | None -> (Scheme.colors 1 palette).(0)
  in
  { ink; paper; accent; size; fonts; palette; scheme; locale }

let default = v ()

(* Viridis from 0.4 up: below, its colours fade into dark paper, down to about
   1.1:1 at its low end; from 0.4 they read on gray 0.1 at 3:1 or more. *)
let dark_scheme =
  Scheme.ramp
    (Array.init 13 (fun i ->
         Scheme.color Scheme.viridis (0.4 +. (0.05 *. Float.of_int i))))

let dark =
  v ~ink:(Color.gray 0.92) ~paper:(Color.gray 0.1) ~palette:Scheme.tableau10
    ~scheme:dark_scheme ()

let talk = v ~size:16. ()
let poster = v ~size:20. ()
let ink th = th.ink
let paper th = th.paper
let accent th = th.accent
let size th = th.size
let fonts th = th.fonts
let palette th = th.palette
let scheme th = th.scheme
let locale th = th.locale

let equal th th' =
  Color.equal th.ink th'.ink
  && Color.equal th.paper th'.paper
  && Color.equal th.accent th'.accent
  && Float.equal th.size th'.size
  && List.equal Font.equal th.fonts th'.fonts
  && Scheme.equal th.palette th'.palette
  && Scheme.equal th.scheme th'.scheme
  && Locale.equal th.locale th'.locale

let pp ppf th =
  Format.fprintf ppf
    "@[<v 1>(theme@ ink %a@ paper %a@ accent %a@ size %a@ fonts %a@ palette \
     %a@ scheme %a@ locale %a)@]"
    Color.pp th.ink Color.pp th.paper Color.pp th.accent Float_print.pp th.size
    (Format.pp_print_list ~pp_sep:Format.pp_print_space Font.pp)
    th.fonts Scheme.pp th.palette Scheme.pp th.scheme Locale.pp th.locale
