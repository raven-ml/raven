(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('b, 'd) number = (float, 'b, 'd) Nx.t
type ('b, 'd) point = (float, 'b, 'd) Nx.t
type ('b, 'd) vector = (float, 'b, 'd) Nx.t
type ('b, 'd) line = (float, 'b, 'd) Nx.t
type ('b, 'd) plane = (float, 'b, 'd) Nx.t
type ('b, 'd) sphere = (float, 'b, 'd) Nx.t
type ('b, 'd) circle = (float, 'b, 'd) Nx.t
type ('b, 'd) motion = (float, 'b, 'd) Nx.t
type ('b, 'd) twist = (float, 'b, 'd) Nx.t

module Motion = Motion
module Twist = Twist
module Point = Point
module Vector = Vector
module Line = Line
module Plane = Plane
module Sphere = Sphere
module Circle = Circle

module Algebra = struct
  include Algebra
  include Kind.Conversions
end
