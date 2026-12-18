"""Goldens of tinygrad/codegen/decomp/dtype.py: the kernels of `Tensor`
programs as the pass that emulates data types receives them, and what the pass
makes of them.

A golden `<type>_<kernel>.golden` holds a sink of two sources: the kernel that
the codegen pipeline for the CPU hands to its "decomp dtypes" pass when `<type>`
is emulated (EMULATED_DTYPES), and that kernel rewritten by the pass,
`pm_dtype_decomps + pm_commit_weak`. The pass reads the target only through its
data types, so it runs for two targets: one that has every data type and is
told to emulate `<type>`, and one that lacks `<type>`. The generator checks that
both make the same graph, which the golden holds.

The conversions of a narrow float are IEEE conversions in tolk, so for the
narrow floats the pass runs with `f2f` held opaque: each is a call of code
in the target's language, of the type `f2f` returns, on its operand, whose
code names it and its arguments, `f2f <from> <to> <sat>`. Everything else in the graph
is tinygrad's. A cast to a narrow float from a type more precise than a float32,
an emulated 64-bit integer among them, narrows its operand otherwise in tolk, so
no golden holds one. """

from dataclasses import replace

from golden import graph
from graph import kernels, stage
from tinygrad import Tensor, dtypes
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.helpers import DEV, Context, Target
from tinygrad.renderer import Renderer
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp, graph_rewrite
from tinygrad.uop.weak import pm_commit_weak
import tinygrad.codegen.decomp.dtype as decomp

DEV.value = "CPU"
CPU = ClangRenderer(Target("CPU", "CLANG", "x86_64,x86-64"))


class Lacking(Renderer):
    """A renderer without the data types `lacks`."""
    def __init__(self, lacks):
        super().__init__(Target())
        self.lacks = lacks
    def supported_dtypes(self): return super().supported_dtypes() - self.lacks


def name(dt): return repr(dt)[len("dtypes."):]


def opaque_f2f(v, fr, to, sat=True):
    dt = to if fr.bitsize < to.bitsize else decomp.f2f_dt[to]
    return UOp.native(f"f2f {name(fr)} {name(to)} {sat}", shape=v.shape, dtype=dt, fmt=True).call(v)


def emulate(kernel, renderer, floats):
    f2f = decomp.f2f
    if floats: decomp.f2f = opaque_f2f
    try:
        return graph_rewrite(kernel, decomp.pm_dtype_decomps + pm_commit_weak, ctx=renderer)
    finally:
        decomp.f2f = f2f


# The host upcasts no kernel without a reduce but its masked ones, so the
# kernels that show the pass vectors of 4 ask for them.
VECTORS = (Opt(OptOps.SPLIT, 0, (4, AxisType.UPCAST)),)


def declare(golden, emulated, program, opts=VECTORS):
    """Declare the golden `golden` of the kernel of `program()`, optimised by
    `opts` (by the heuristic when None), when the data types `emulated` are
    emulated."""
    floats = any(dt in dtypes.floats for dt in emulated)
    lacks = set(emulated) | ({dtypes.ulong} if dtypes.long in emulated else set())

    def fn():
        with Context(EMULATED_DTYPES=",".join(name(dt) for dt in emulated)):
            kernel = kernels(program())[-1]
            if opts is not None: kernel = kernel.replace(arg=replace(kernel.arg or KernelInfo(), opts_to_apply=opts))
            kernel = stage("decomp dtypes", kernel, CPU)
            told = emulate(kernel, Renderer(Target()), floats)
        lacking = emulate(kernel, Lacking(lacks), floats)
        if told is not lacking: raise RuntimeError(f"{golden}: the two targets emulate differently")
        return UOp.sink(kernel, told)

    fn.__name__ = golden
    graph(fn)


def empty(n, dt): return Tensor.empty(n, dtype=dt)


NARROW = [dtypes.half, dtypes.bfloat16, dtypes.fp8e4m3, dtypes.fp8e5m2, dtypes.fp8e4m3fnuz, dtypes.fp8e5m2fnuz]


def narrow_kernels(dt):
    storage = dtypes.uint8 if dt.itemsize == 1 else dtypes.uint16
    return {
        # arithmetic in float32 on loaded values, stored back, over vectors of 4
        "add": lambda: empty(16, dt) + empty(16, dt),
        "mulsub": lambda: empty(8, dt) * empty(8, dt) - empty(8, dt),
        "maximum": lambda: empty(8, dt).maximum(empty(8, dt)),
        "where": lambda: (empty(8, dtypes.bool)).where(empty(8, dt), empty(8, dt)),
        "exp2": lambda: empty(16, dt).exp2(),
        "sqrt": lambda: empty(16, dt).sqrt() + 1,
        # a reduction, which accumulates in float32
        "sum": lambda: Tensor.empty(4, 8, dtype=dt).sum(1),
        # a comparison, stored as a boolean
        "lt": lambda: empty(8, dt) < empty(8, dt),
        # casts from and to the type
        "from_float": lambda: empty(16, dtypes.float).cast(dt),
        "to_float": lambda: empty(16, dt).cast(dtypes.float) * 2,
        "from_char": lambda: empty(8, dtypes.int8).cast(dt),
        "to_char": lambda: empty(8, dt).cast(dtypes.int8),
        # copies: a reversal, a gather by an index tensor, and a padding, whose
        # load is masked and whose fill is a constant of the type
        "flip": lambda: empty(16, dt).flip(0).contiguous(),
        "gather": lambda: empty(16, dt)[empty(4, dtypes.int32)],
        "pad": lambda: empty(8, dt).pad(((2, 2),), value=1.5),
        # bit reinterpretations from and to the unsigned integer of its width
        "bitcast_to_storage": lambda: empty(16, dt).bitcast(storage),
        "bitcast_from_storage": lambda: empty(16, storage).bitcast(dt),
        "bitcast_sum": lambda: (empty(16, dt) + 1).bitcast(storage),
    }


# the reduction, and the gather, whose masked axis the heuristic upcasts whole
HEURISTIC = ("sum", "gather")

for dt in NARROW:
    for kernel, program in narrow_kernels(dt).items():
        declare(f"{name(dt)}_{kernel}", [dt], program, None if kernel in HEURISTIC else VECTORS)

# two emulated floats in one kernel, rewritten in the promotion order
declare("half_fp8e4m3_cast", [dtypes.half, dtypes.fp8e4m3],
        lambda: empty(16, dtypes.half).cast(dtypes.fp8e4m3))
declare("bfloat16_half_cast", [dtypes.half, dtypes.bfloat16],
        lambda: empty(16, dtypes.bfloat16).cast(dtypes.half))


def long_kernels(dt):
    return {
        "add": lambda: empty(8, dt) + empty(8, dt),
        "sub": lambda: empty(8, dt) - empty(8, dt),
        "neg": lambda: -empty(8, dt),
        "mul": lambda: empty(8, dt) * empty(8, dt),
        # a division unrolls its 64 steps: the golden of the signed one is the
        # quotient, of the unsigned one the remainder
        **({"div": lambda: empty(8, dt) // empty(8, dt)} if dt is dtypes.long else
           {"mod": lambda: empty(8, dt) % empty(8, dt)}),
        "shl": lambda: empty(8, dt) << 3,
        "shr": lambda: empty(8, dt) >> 5,
        "shl_by": lambda: empty(8, dt) << empty(8, dt),
        "xor": lambda: empty(8, dt) ^ empty(8, dt),
        "and_or": lambda: (empty(8, dt) & empty(8, dt)) | empty(8, dt),
        "lt": lambda: empty(8, dt) < empty(8, dt),
        "eq": lambda: empty(8, dt) == empty(8, dt),
        "maximum": lambda: empty(8, dt).maximum(empty(8, dt)),
        "where": lambda: empty(8, dtypes.bool).where(empty(8, dt), empty(8, dt)),
        "sum": lambda: Tensor.empty(4, 8, dtype=dt).sum(1),
        # a padding, whose load is masked
        "pad": lambda: empty(8, dt).pad(((2, 2),), value=7),
        # a constant splits into its two words by value
        "add_const": lambda: empty(8, dt) + (2**40 + 5),
        "from_int": lambda: empty(8, dtypes.int32).cast(dt),
        "from_uint": lambda: empty(8, dtypes.uint32).cast(dt),
        "from_bool": lambda: empty(8, dtypes.bool).cast(dt),
        "to_char": lambda: empty(8, dt).cast(dtypes.int8),
        # casts from and to floats: a float32 and a half, which widens first,
        # split into words; a long rounds to a float32 or a double once
        "from_float": lambda: empty(8, dtypes.float).cast(dt),
        "from_half": lambda: empty(8, dtypes.half).cast(dt),
        "to_float": lambda: empty(8, dt).cast(dtypes.float),
        "to_double": lambda: empty(8, dt).cast(dtypes.double),
        "bitcast": lambda: empty(8, dt).bitcast(dtypes.ulong if dt is dtypes.long else dtypes.long),
    }


for dt in (dtypes.long, dtypes.ulong):
    for kernel, program in long_kernels(dt).items():
        declare(f"{name(dt)}_{kernel}", [dtypes.long], program, None if kernel in HEURISTIC else VECTORS)

# an unsigned 64-bit integer is emulated with the signed one, so naming it alone
# emulates nothing
declare("ulong_named_alone", [dtypes.ulong], lambda: empty(8, dtypes.ulong) + empty(8, dtypes.ulong))
