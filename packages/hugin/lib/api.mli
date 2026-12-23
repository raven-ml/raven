(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The public names the built-in marks use, which {!Hugin} includes.

    {!Marks} opens this module and names nothing else of the library but
    {!Figure.Fields}, for a warning, so a user can write each built-in mark
    against {!Hugin}. Every name here is documented in {!Hugin}; {!kind} is
    {!Channel.scale_kind}. *)

module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
module Affine = Hugin_gg.Affine
module Path = Hugin_gg.Path
module Stroke = Hugin_gg.Stroke
module Color = Hugin_gg.Color
module Font = Hugin_font.Font
module Text = Hugin_text.Text
module Picture = Hugin_vg.Picture
module Renderable = Hugin_vg.Renderable
module Locale = Hugin_kit.Locale
module Number = Hugin_kit.Number
module Time = Hugin_kit.Time
module Scale = Hugin_kit.Scale
module Scheme = Hugin_kit.Scheme
module Symbol = Hugin_kit.Symbol
module Dash = Hugin_kit.Dash
module Curve = Hugin_kit.Curve
module Stack = Hugin_kit.Stack
module Stats = Hugin_kit.Stats

(* Figures *)

type t = Figure.t

(* Channels *)

type ('d, 'r) channel = ('d, 'r) Channel.t

val num :
  ?scale:float Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  ('a, 'b, Nx.host) Nx.t ->
  (float, 'r) channel

val time :
  ?scale:Time.t Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  Time.resolution ->
  ('a, 'b, Nx.host) Nx.t ->
  (Time.t, 'r) channel

val cat :
  ?scale:string Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  ?labels:string array ->
  ('a, 'b, Nx.host) Nx.t ->
  (string, 'r) channel

val strings :
  ?scale:string Scale.t ->
  ?title:string ->
  string array ->
  (string, 'r) channel

val floats :
  ?scale:float Scale.t -> ?title:string -> float array -> (float, 'r) channel

val instants :
  ?scale:Time.t Scale.t -> ?title:string -> Time.t array -> (Time.t, 'r) channel

val dim :
  ?scale:string Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  ?labels:string array ->
  int ->
  (string, 'r) channel

val index :
  ?scale:float Scale.t -> ?title:string -> int -> (float, 'r) channel

val const : 'r -> ('d, 'r) channel
val map_range : ('r -> 'r) -> ('d, 'r) channel -> ('d, 'r) channel
val unkeyed : ('d, 'r) channel -> ('d, 'r) channel
val edges : ?axis:int -> ('d, float) channel -> ('d, float) channel
val centers : ('d, float) channel -> ('d, float) channel

val within :
  (string, float) channel -> (string, float) channel -> (string, float) channel

val edges_axis : ('d, 'r) channel -> int option
val kind : ('d, 'r) channel -> 'd Scale.kind option
val varies : int array -> ('d, 'r) channel -> int -> bool

(* Extending *)

module Coord = Coord
module Theme = Theme
module Role = Role
module Mark = Mark
