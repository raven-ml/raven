"""Goldens of tinygrad/codegen/indexing.py: movements as index arithmetic.

`movement_<case>.golden` is the sink of the indices that `apply_movement_op`
gives for one movement of a source, from indices into the result that are
ranges, or expressions of them.
"""

from golden import graph
from tinygrad.uop.ops import AxisType, Ops, UOp
from tinygrad.codegen.indexing import apply_movement_op


def rng(n, axis): return UOp.range(n, axis, AxisType.WEAK)
def ranges(*shape): return tuple(rng(n, axis) for axis, n in enumerate(shape))
def moved(op, in_shape, arg, rngs):
    return UOp.sink(*apply_movement_op(op, in_shape, arg, rngs))

N = UOp.variable("n", 1, 8)

MOVEMENTS = {
    "shrink": lambda: moved(Ops.SHRINK, (8, 6), ((2, 4), (0, 6)), ranges(4, 6)),
    "permute": lambda: moved(Ops.PERMUTE, (2, 3, 4), (2, 0, 1), ranges(4, 2, 3)),
    "expand": lambda: moved(Ops.EXPAND, (3,), (2, 4), ranges(2, 4, 3)),
    "expand_symbolic": lambda: moved(Ops.EXPAND, (3,), (N,), (rng(N, 0), rng(3, 1))),
    "pad": lambda: moved(Ops.PAD, (4, 4), ((1, 7), (0, 4)), ranges(7, 4)),
    "pad_end": lambda: moved(Ops.PAD, (4, 4), ((0, 6), (0, 4)), ranges(6, 4)),
    "pad_symbolic": lambda: moved(Ops.PAD, (N, 4), ((1, N + 2), (0, 4)), (rng(N + 2, 0), rng(4, 1))),
    "reshape_flatten": lambda: moved(Ops.RESHAPE, (2, 3), (6,), ranges(6)),
    "reshape_unflatten": lambda: moved(Ops.RESHAPE, (6,), (2, 3), ranges(2, 3)),
    "reshape_regroup": lambda: moved(Ops.RESHAPE, (4, 6), (3, 8), ranges(3, 8)),
    "reshape_unit_axes": lambda: moved(Ops.RESHAPE, (1, 4, 1), (4,), ranges(4)),
    "reshape_symbolic": lambda: moved(Ops.RESHAPE, (N, 4), (N * 4,), (rng(N * 4, 0),)),
    "reshape_of_flipped": lambda: moved(Ops.RESHAPE, (12,), (3, 4), (2 - rng(3, 0), rng(4, 1))),
    "reshape_of_padded": lambda: moved(Ops.RESHAPE, (8,), (2, 4),
                                       ((rng(3, 0) - 1).valid(rng(3, 0) >= 1), rng(4, 1))),
}


def declare_movement(name, case):
    def given(): return case()
    given.__name__ = f"movement_{name}"
    graph(given)


for name, case in MOVEMENTS.items():
    declare_movement(name, case)
