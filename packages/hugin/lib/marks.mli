(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The built-in marks. *)

open Api

val dot :
  ?fill:('f, Color.t) channel ->
  ?stroke:('s, Color.t) channel ->
  ?opacity:('o, float) channel ->
  ?size:(float, float) channel ->
  ?symbol:(string, Symbol.t) channel ->
  ?angle:(float, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  x:('x, float) channel ->
  y:('y, float) channel ->
  unit ->
  t

val line :
  ?x:('x, float) channel ->
  ?stroke:('s, Color.t) channel ->
  ?fill:('f, Color.t) channel ->
  ?width:('w, float) channel ->
  ?dash:(string, Dash.t) channel ->
  ?opacity:('o, float) channel ->
  ?curve:Curve.t ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  y:('y, float) channel ->
  unit ->
  t

val area :
  ?x:('x, float) channel ->
  ?y2:('y, float) channel ->
  ?fill:('f, Color.t) channel ->
  ?opacity:('o, float) channel ->
  ?curve:Curve.t ->
  ?stack:Stack.offset ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  y:('y, float) channel ->
  unit ->
  t

val rect :
  ?x:('x, float) channel ->
  ?x2:('x, float) channel ->
  ?y:('y, float) channel ->
  ?y2:('y, float) channel ->
  ?fill:('f, Color.t) channel ->
  ?stroke:('s, Color.t) channel ->
  ?opacity:('o, float) channel ->
  ?stack:Stack.offset ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  unit ->
  t

val rule :
  ?x:('x, float) channel ->
  ?x2:('x, float) channel ->
  ?y:('y, float) channel ->
  ?y2:('y, float) channel ->
  ?stroke:('s, Color.t) channel ->
  ?width:('w, float) channel ->
  ?dash:(string, Dash.t) channel ->
  ?opacity:('o, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  unit ->
  t

val abline :
  ?stroke:('s, Color.t) channel ->
  ?width:('w, float) channel ->
  ?dash:(string, Dash.t) channel ->
  ?opacity:('o, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  slope:(float, float) channel ->
  intercept:(float, float) channel ->
  unit ->
  t

val text :
  ?fill:('f, Color.t) channel ->
  ?opacity:('o, float) channel ->
  ?angle:(float, float) channel ->
  ?halign:Text.Layout.halign ->
  ?valign:Text.Layout.valign ->
  ?dx:(float, float) channel ->
  ?dy:(float, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  x:('x, float) channel ->
  y:('y, float) channel ->
  text:('t, Text.t) channel ->
  unit ->
  t

val image :
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  ('a, 'b, Nx.host) Nx.t ->
  t

val contour :
  ?x:('x, float) channel ->
  ?y:('y, float) channel ->
  ?opacity:('o, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  fill:(float, Color.t) channel ->
  unit ->
  t

val isoline :
  ?x:('x, float) channel ->
  ?y:('y, float) channel ->
  ?stroke:('s, Color.t) channel ->
  ?width:('w, float) channel ->
  ?dash:(string, Dash.t) channel ->
  ?opacity:('o, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  ?levels:float array ->
  z:(float, Color.t) channel ->
  unit ->
  t

val key : Mark.rows -> Picture.t
(** [key rows] is the key of a mark that gives no swatch: the symbol {!dot}
    draws if it binds [symbol] or [size], else the box {!rect} draws if it binds
    [fill], else the segment {!rule} draws. *)
