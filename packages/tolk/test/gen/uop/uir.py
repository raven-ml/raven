"""Goldens of tinygrad/uop/uir.py: graphs written one node a line by
`render_uir`.

An input golden is a sink in the graph format of test/README.md. Each text
golden is what `render_uir` writes for a graph golden's sink, or, for
`roots_uir`, for each of its sources as a root, the texts separated by blank
lines.
"""

import dataclasses

from golden import graph, text
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.dtype import AddrSpace, Invalid, dtypes
from tinygrad.helpers import Context, Target
from tinygrad.renderer import Estimates
from tinygrad.uop import Ops
from tinygrad.uop.ops import AxisType, KernelInfo, ProgramInfo, StageOpts, UOp
from tinygrad.uop.uir import render_uir


def uir(root, color=False): return render_uir(root, color=color) + "\n"


def replaced(u, **fields):
    """`u` with the fields of its argument `fields` replaced."""
    return u.replace(arg=dataclasses.replace(u.arg, **fields))


# A kernel

def kernel():
    out, inp = UOp.param(0, dtypes.float, 16), UOp.param(1, dtypes.float, 16)
    n = UOp.variable("n", 1, 4)
    gidx, r = UOp.special(4, "gidx0"), UOp.range(4, 0, AxisType.LOOP)
    i = gidx * 4 + r
    value = inp.index(i).load() * UOp.const(1.5, dtypes.float) + UOp.const(0.5)
    guarded = UOp(Ops.CMPLT, src=(r, n)).where(value, UOp.const(0.0, dtypes.float))
    return UOp.sink(out.index(i).store(guarded).end(r), arg=KernelInfo(name="k"))


@graph
def program(): return kernel()


@text
def program_uir(): return uir(kernel())


@text
def program_uir_colored():
    with Context(NO_COLOR=0): return uir(kernel(), color=True)


# Every form of argument: constants of each kind, inline in their users;
# storage and variables with each option; ranges, kernels, calls, natives,
# reductions, casts, copies, stages, programs, tensor cores, and arguments
# written as a word, a quoted string or an object.
def arguments():
    floats = [1.5, -0.0, 0.1, 1e16, float("inf"), float("-inf"), float("nan"), 5e-324, 2.0 ** -1022, -1e-300]
    consts = [UOp.const(True), UOp.const(False), UOp.const(3), UOp.const(-5), UOp.const(2**70), UOp.const(1.5),
              UOp.const(0.1), UOp.const(float("inf")), UOp.const(float("nan")), UOp.const(-0.0), UOp.const(Invalid),
              UOp.const(-5, dtypes.int32), UOp.const(12345678901234, dtypes.int64), UOp.const(200, dtypes.uint8),
              UOp.const(1.5, dtypes.half), UOp.const(2.0, dtypes.bfloat16),
              *[UOp.const(v, dtypes.float32) for v in floats], *[UOp.const(v, dtypes.float64) for v in floats]]
    a = UOp.variable("a", 1, 5)
    storage = [
        UOp.param(0, dtypes.float, 16),
        UOp.param(1, dtypes.int, 4, name="w"),
        UOp.param(2, dtypes.half, 8, device="CPU"),
        UOp.param(3, dtypes.half, 8, device="DISK:/tmp/a b"),
        UOp.param(4, dtypes.int, 4, volatile=True),
        UOp.param(5, dtypes.int, vmin_vmax=(0, 10), addrspace=AddrSpace.ALU),
        replaced(UOp.param(10, dtypes.float, 4), bind_on_realize=True),
        UOp.variable("x", -1.0, 1.0, dtypes.float),
        UOp.variable("g", False, True, dtypes.bool),
        UOp.placeholder((4,), dtypes.float, slot=6, addrspace=AddrSpace.LOCAL),
        UOp.placeholder((4,), dtypes.int, slot=7, addrspace=AddrSpace.REG),
        UOp.alloc((4,), dtypes.float, slot=8),
        a, a.bind(3),
        UOp.param(11, dtypes.float, 4).as_extern(1),
        # names that are no word, or a keyword, are quoted
        UOp.param(12, dtypes.int32, name="has space %1"),
        UOp.param(13, dtypes.int32, name="[x]"),
        UOp.param(14, dtypes.int32, name="nan"),
        UOp.param(15, dtypes.int32, name="it's"),
        # a float a variable is bound to is a ConstFloat, an object
        UOp.variable("f", 0.0, 2.0, dtypes.float).bind(UOp.const(1.5)),
    ]
    # tolk has no device axis: it compiles for one device (see the README)
    ranges = [UOp.range(4, 0, t) for t in AxisType if t is not AxisType.DEVICE] + [UOp(Ops.RANGE, src=(UOp.const(4),), arg=(AxisType.LOOP, 1, 2))]
    body = UOp.param(0, dtypes.float, 4).index(UOp.const(0)).store(1.0).sink()
    buf = UOp.param(9, dtypes.float, 4)
    n = UOp.variable("n", 1, 64)
    x, y = storage[7], UOp.variable("y", -1.0, 1.0, dtypes.float)
    kernels = [
        UOp.sink(UOp.const(1), arg=KernelInfo(name="named")),
        UOp.sink(UOp.const(2), arg=KernelInfo(name="opt k", applied_opts=(Opt(OptOps.SPLIT, 0, (4, AxisType.UPCAST)),
                 Opt(OptOps.PADTO, 1, 32)), opts_to_apply=(), beam=2, optimized=True, kernel=False)),
        # an object holding nodes writes their repr, on one line
        UOp.sink(UOp.const(3), arg=KernelInfo(estimates=Estimates(ops=n * 2, lds=4, mem=n))),
    ]
    programs = [
        UOp(Ops.PROGRAM, src=(body,), arg=ProgramInfo()),
        # a node in an argument is its line where an earlier one holds it
        UOp(Ops.PROGRAM, src=(UOp.sink(buf.index(a).store(1.0)),),
            arg=ProgramInfo(global_size=(a, 1, 1), local_size=(n, 2, 1), params=(buf, a), globals=(9,), outs=(9,),
                            ins=(), target=Target.parse("CPU:CLANG"))),
        UOp(Ops.PROGRAM, src=(body,), arg=ProgramInfo(target=Target.parse("CPU:CLANG:x86_64:opt=1"))),
    ]
    stages = [
        UOp(Ops.STAGE, src=(x + y, ranges[0]), arg=StageOpts(None, AddrSpace.LOCAL)),
        UOp(Ops.STAGE, src=(x + y, ranges[0]), arg=StageOpts("CPU", removable=True)),
    ]
    mats = [UOp.param(16 + i, dtypes.half, 8) for i in range(3)]
    others = [
        body.call(buf),
        body.call(buf, precompile=True),
        UOp.native("sqrt", dtype=dtypes.float64).call(UOp.const(16.0, dtypes.float64)),
        UOp(Ops.REDUCE, src=(buf, ranges[0]), arg=(Ops.ADD, 0)),
        UOp(Ops.REDUCE, src=(buf, ranges[0]), arg=(Ops.MAX, 1)),
        a.cast(dtypes.long), UOp(Ops.BITCAST, src=(a.cast(dtypes.int),), arg=dtypes.float),
        buf.copy_to_device("CPU"),
        buf.copy_to_device("CPU:1"),
        UOp.special(4, "lidx1"),
        UOp.native("abs({0})", dtype=dtypes.int, fmt=True).call(a, inline=True),
        UOp(Ops.SOURCE, arg="int main() { return 0; }"),
        UOp(Ops.BINARY, arg=b"ab\x00`\n"),
        UOp(Ops.WMMA, src=tuple(mats), arg=((8, 16, 16), dtypes.half, 32, None)),
        UOp(Ops.WMMA, src=tuple(mats), arg=((8, 16, 16), dtypes.half, 32,
            ((((AxisType.UPCAST, 1), 2),), (((AxisType.UPCAST, 2), 2), ((AxisType.UPCAST, 3), 2)), ()))),
        UOp(Ops.ADD, src=(a, n), arg="fusable"),
        UOp(Ops.AFTER, src=(buf, buf.index(UOp.const(0)).store(1.0)), arg=True),
        UOp.stack(UOp.const(1), UOp.const(2)), UOp(Ops.STACK, src=()), UOp.stack(a, UOp.const(2)),
        a + UOp.stack(UOp.const(1), UOp.const(2)),
    ]
    return UOp.sink(*consts, *[c + 0 for c in consts[:3]], *storage, *ranges, *kernels, *programs, *stages, *others)


@graph
def args(): return arguments()


@text
def args_uir(): return uir(arguments())


# A kernel's text, from test_uir_render.py's test_format.
def store_kernel_graph():
    a, r = UOp.param(0, dtypes.float32, (4,)), UOp.range(4, 0)
    return UOp(Ops.END, (UOp(Ops.STORE, (UOp(Ops.INDEX, (a, r)), UOp.const(1.0))), r)).sink(arg=KernelInfo())


@graph
def store_kernel(): return store_kernel_graph()


@text
def store_kernel_uir(): return uir(store_kernel_graph())


# A symbolic variable and the arithmetic of bounds and Invalid, from
# test_uir_render.py.
def symbolic_graph():
    n = UOp.variable("n", 1, 64)
    return UOp.sink(((n + 1) * 2) % 7, (n % 5) + UOp.const(Invalid))


@graph
def symbolic_vars(): return symbolic_graph()


@text
def symbolic_vars_uir(): return uir(symbolic_graph())


# Roots, from test_uir_render.py's test_args: a root with no line of its own
# is its value, on a line of its own; an argument equal to its defaults keeps
# its first field.
ROOTS = [
    UOp.const(1),
    UOp.const(-0.0),
    UOp.stack(UOp.const(1), UOp.const(2)),
    UOp(Ops.STACK),
    UOp.sink(UOp.const(1), arg=KernelInfo()),
    UOp(Ops.PROGRAM, src=(UOp.sink(arg=KernelInfo()),), arg=ProgramInfo()),
]


@graph
def roots(): return UOp.sink(*ROOTS)


@text
def roots_uir(): return "\n".join(uir(r) for r in ROOTS)
