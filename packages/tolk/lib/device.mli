(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Devices as a compiler sees them: the renderer that writes a device's
    programs.

    A device is named by its kind, the [DEVICE] field of a {!Helpers.Target.t}:
    ["CPU"], ["METAL"], ["CUDA"], ["NV"] or ["AMD"]. This module opens no
    device: opening one, allocating its memory and running programs on it are
    the runtime's. *)

val renderer : Helpers.Target.t -> Renderer.t
(** [renderer t] is the renderer of programs for [t]: the renderer of [t]'s
    device, made for [t].

    A target's [RENDERER] field names one of its device's renderers, and a
    target that names none has the first:
    - ["CPU"]: ["CLANG"], {!Cstyle.clang}, and ["X86"], {!X86.renderer},
      ["ARM64"], {!Arm64.renderer}, and ["RISCV64"], {!Riscv64.renderer}, which
      write a machine's instructions and need no compiler. Where
      {!Setting.machine_code} is set on the calling domain, a target that names
      none has its machine's;
    - ["METAL"]: ["METAL"], {!Cstyle.metal};
    - ["CUDA"] and ["NV"]: ["CUDA"], {!Cstyle.cuda}, and ["NVIDIA"],
      {!Nvidia.renderer}, which writes the GPU's instructions and needs no
      compiler;
    - ["AMD"]: ["HIP"], {!Cstyle.hip}, and ["AMD"], {!Amd.renderer}, which
      writes the GPU's instructions and needs no compiler.

    A GPU's target that names none has the first renderer in
    {!Setting.gpu_renderers}, on the calling domain, that is one of its
    device's. The setting is a preference: a device that has none of those it
    names has its first.

    A renderer is made once for each name and target, and later calls return
    that one, on every domain: calls made concurrently from several domains
    return one renderer.

    Raises [Invalid_argument] naming [t]'s device if it is not one of these
    devices, the renderer [t] names if it is none of its device's, a name of
    {!Setting.gpu_renderers} that no GPU's renderer has, if [t] is a GPU's and
    names none, or [t]'s architecture if it is malformed or unknown;
    {!Renderer.Uncomputable} as {!X86.renderer} does for a processor below
    x86-64-v3; and [Failure] as the renderer does if its compiler's library is
    missing, and as {!Nvidia.renderer} and {!Amd.renderer} do for a GPU of
    another generation. It keeps no renderer for [t] where it raises. *)
