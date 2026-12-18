"""Goldens of tinygrad/device.py: the renderer a device picks for a DEV
setting.

The table `renderers` gives, for each DEV setting, device and architecture
the device reports, the target `select_renderer` is given and its outcome: the
renderer it picks (`ok`), the error of `select_by_name` when the target names a
renderer the device lacks (`no renderer`), or the failure of the renderer itself
on the target (`renderer fails`), whose text is Python's.
A device lists the renderers of its class (`runtime/ops_*.py`) that tolk ports.
"""

import tinygrad.runtime.support.compiler_amd as compiler_amd

# Making a HIP renderer makes its compiler, which asserts that comgr is loaded;
# comgr is absent where the goldens are generated, and no case compiles.
compiler_amd.c.DLL._loaded_[compiler_amd.comgr.dll.nm] = compiler_amd.comgr.dll

from types import SimpleNamespace

from golden import table
from tinygrad.device import Device, renderer_name, select_renderer
from tinygrad.helpers import DEV, Context
from tinygrad.renderer.cstyle import ClangRenderer, CUDARenderer, HIPRenderer, MetalRenderer

# The renderers of each device tolk ports, in place of those its class lists.
RENDERERS = {"CPU": [ClangRenderer], "METAL": [MetalRenderer], "CUDA": [CUDARenderer], "NV": [CUDARenderer],
             "AMD": [HIPRenderer]}
Device.get_class = lambda device: SimpleNamespace(renderers=RENDERERS[device])

# The architecture each device reports, and none.
ARCHES = {"CPU": "arm64,apple-m1", "METAL": "Apple9", "CUDA": "sm_89", "NV": "sm_80", "AMD": "gfx1100"}

DEVS = [
    "",
    "CPU", "METAL", "CUDA", "NV", "AMD",
    "CPU:CLANG", "METAL:METAL", "CUDA:CUDA", "NV:CUDA", "AMD:HIP",
    ":CLANG", ":HIP", "::gfx942",
    "CPU::x86_64,znver2", "METAL::Apple6", "CUDA::sm_75", "NV::sm_90", "AMD::gfx950",
    "CPU:TYPO", "CPU:CLANGJIT", "CPU:LLVM", "CUDA:PTX", "NV:CUD", "AMD:HIPP", "METAL:METL",
    "CPU::sparc,v9", "CPU::arm64", "CPU::riscv64,native", "METAL::AppleX", "CUDA::sm_x", "CUDA::gfx1100",
    "AMD:HIP;CPU:CLANG", "PCI:1+AMD", "USB+AMD::gfx1201;CPU::x86_64,x86-64", "QCOM;NV::sm_86",
]


def select(dev, device, arch):
    """The renderer `select_renderer` picks under DEV=`dev` for `device`
    reporting `arch`."""
    with Context(DEV=dev):
        target = DEV.target(device, **({"arch": arch} if arch else {}))
    try:
        r = select_renderer(target)
    except Exception as e:
        if str(e).startswith(f"{device} has no renderer"): return target, "", "no renderer", str(e)
        # Each device has one renderer, whose own failure is raised as it is.
        return target, renderer_name(RENDERERS[device][0], device), "renderer fails", ""
    return r.target, renderer_name(type(r), device), "ok", ""


@table
def renderers():
    rows = []
    for dev in DEVS:
        for device in RENDERERS:
            for arch in ("", ARCHES[device]):
                target, name, outcome, error = select(dev, device, arch)
                rows.append((dev, device, arch, repr(target), name, outcome, error))
    return ["dev", "device", "arch", "target", "renderer", "outcome", "error"], rows

