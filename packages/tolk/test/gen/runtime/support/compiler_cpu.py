"""Goldens of tinygrad/runtime/support/compiler_cpu.py: the kernels that the
compiler suite renders with Clang, compiles and runs.

The input golden `kernels` holds one `Ops.LINEAR` per kernel, whose arg is
the kernel's name and whose sources are its nodes, linearized as `to_program`
linearizes them for Clang:
- `add`, the sum of two buffers of 16 floats, which test/device/cpu/test_cpu.py
  compiles for x86_64 with and without AVX;
- `sqrt`, the square roots of a buffer of 16 floats;
- `half_add`, the sum of two buffers of one half, which
  test/null/test_compile_failures.py compiles for Apple's processors;
- `muladd`, a product plus a buffer, 16 floats, whose rendered expression a
  compiler that contracts would fuse into one multiply-add;
- `half_neg`, `half_abs` and `half_copysign`, a negation, an absolute value and
  a copysign of 32 halves, the last two as rune writes them, and `half_min`,
  the minimum of 32 floats converted to halves, which negates the halves:
  vectors of more than 16 halves, on which Clang 18 crashed for an x86
  processor with AVX-512.
"""

from golden import graph
import graph as graphs
from tinygrad import Tensor, dtypes
from tinygrad.codegen import full_rewrite_to_sink, linearize_cleanups
from tinygrad.codegen.late.linearizer import linearize
from tinygrad.helpers import Target
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.uop.ops import Ops, UOp


def empty(*shape, dtype=dtypes.float):
    return Tensor.empty(*shape, device="NULL", dtype=dtype)


def linearized(out, ren):
    (ast,) = graphs.kernels(out)
    return linearize_cleanups(linearize(full_rewrite_to_sink(ast, ren, optimize=True)))


# An absolute value and a copysign of halves as rune writes them: the bits
# without the sign, and a selection of a negation by the sign bit.
def half_abs(x):
    return (x.bitcast(dtypes.uint16) & 0x7FFF).bitcast(dtypes.half)


def half_copysign(m, x):
    return (x.bitcast(dtypes.int16) < 0).where(-m, m)


KERNELS = [
    ("add", lambda: empty(16) + empty(16)),
    ("sqrt", lambda: empty(16).sqrt()),
    ("half_add", lambda: empty(1, dtype=dtypes.half) + empty(1, dtype=dtypes.half)),
    ("muladd", lambda: empty(16) * empty(16) + empty(16)),
    ("half_neg", lambda: -empty(32, dtype=dtypes.half)),
    ("half_abs", lambda: half_abs(empty(32, dtype=dtypes.half))),
    ("half_copysign", lambda: half_copysign(empty(32, dtype=dtypes.half), empty(32, dtype=dtypes.half))),
    ("half_min", lambda: empty(32).cast(dtypes.half).min()),
]


@graph
def kernels():
    ren = ClangRenderer(Target("CPU", "CLANG", "x86_64,x86-64"))
    return UOp.sink(*[UOp(Ops.LINEAR, src=tuple(linearized(build(), ren)), arg=name) for name, build in KERNELS])
