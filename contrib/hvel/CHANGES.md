# Changelog

All notable changes to Hvel are documented in this file.

## Unreleased

- Add `Sphere.of_surface`, `Sphere.normalize`, `Sphere.curvature`,
  `Sphere.normal_at`, `Sphere.closest`, `Sphere.scale`, `Circle.of_line`,
  `Circle.scale`, `Line.scale`, `Motion.scale_translation`,
  `Twist.scale_linear`, `Twist.rate_vector`, `Twist.rate_sphere`,
  `Algebra.{inner, norm2, coefficient, without, where, matrix}`, and the kind
  basis exports `Algebra.{point,line,plane,sphere,circle,motion}_basis`.
- Fix `Algebra.where` to broadcast condition shapes against element batches and
  use per-function error prefixes across `Algebra.{inner, norm2, coefficient,
  without, where}`.
- New library `hvel`, geometry on tensors. `Motion` and `Twist` hold rigid
  motions and velocities. `Point`, `Vector`, `Line`, `Plane`, `Sphere` and
  `Circle` build, move, measure and intersect objects. `Algebra` computes
  formulas of geometric algebra on them.
