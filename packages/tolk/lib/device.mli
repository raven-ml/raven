(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Devices as a compiler sees them: the renderer that writes a device's
    programs, and the kernels a device cannot compute.

    A device is named by its kind, the [DEVICE] field of a {!Helpers.Target.t}:
    ["CPU"], ["METAL"], ["CUDA"], ["NV"] or ["AMD"]. This module opens no
    device: opening one, allocating its memory and running programs on it are
    the runtime's. *)

(** {1:uncomputable Kernels a device cannot compute} *)

exception Uncomputable of { device : string; reason : string }
(** [Uncomputable { device; reason }] is raised where the device named [device]
    ({!Ops.type-device}) cannot compute a kernel the compiler would give it.
    [reason] says why and names the device, as in
    ["a kernel on CPU, where rig links no host code for ppc64le"]. *)

(** {1:renderers Renderers} *)

val renderer : Helpers.Target.t -> (Renderer.t, string) result
(** [renderer t] is the renderer of programs for [t]: the renderer of [t]'s
    device, made for [t].

    A target's [RENDERER] field names one of its device's renderers, and a
    target that names none has the first:
    - ["CPU"]: ["CLANG"], {!Cstyle.clang}, and ["X86"], {!X86.renderer},
      ["ARM64"], {!Arm64.renderer}, or ["RISCV64"], {!Riscv64.renderer}, for its
      processor;
    - ["METAL"]: ["METAL"], {!Cstyle.metal};
    - ["CUDA"] and ["NV"]: ["CUDA"], {!Cstyle.cuda};
    - ["AMD"]: ["HIP"], {!Cstyle.hip}.

    A renderer is made once for each name and target, and later calls return
    that one, on every domain: calls made concurrently from several domains
    return one renderer.

    The error is ["D has no renderer 'R'"] if the target names a renderer [R]
    that is none of its device [D]'s, and the renderer's own message if it
    raises [Invalid_argument] for the target.

    Raises [Invalid_argument] naming [t]'s device if it is not one of these
    devices, and [Failure] as the renderer does if its compiler's library is
    missing, keeping no renderer for [t]. *)
