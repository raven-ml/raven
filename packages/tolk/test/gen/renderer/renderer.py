"""Goldens of tinygrad/renderer/__init__.py: the cost estimates of linearized
kernels, accesses restated at another data type, the data types a renderer
supports, and where `TinyELF.iter_sig` packs a program's arguments.

A kernel is linearized as `to_program` linearizes it, and an input golden holds
one `Ops.LINEAR` per kernel, whose sources are its nodes in order; a table
golden gives each kernel's position among them and its estimates. A symbolic
kernel's estimates are written at each value of its one variable, the `n` it
was built from, which the kernel names after its slot.

Each graph golden `<case>_program` is a program that `to_program` compiles for
a C-family renderer, and the table `layouts` where `TinyELF.iter_sig` packs
its signature. The renderer's compiler is the empty `Compiler`, which takes the
source as the binary, so that the goldens depend on no toolchain.
"""

from dataclasses import replace

from golden import graph, table
from tinygrad import Tensor, Variable, dtypes
from tinygrad.codegen import full_rewrite_to_sink, linearize_cleanups, to_program
from tinygrad.codegen.late.linearizer import linearize
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import EMULATED_DTYPES, Context, Target
from tinygrad.renderer import Compiler, Estimates, Renderer, TinyELF, with_storage
from tinygrad.renderer.cstyle import ClangRenderer, CUDARenderer, MetalRenderer
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp, sym_infer

CPU = ClangRenderer(Target("CPU", arch="arm64,generic"))
CUDA = CUDARenderer(Target("CUDA", arch="sm_80"))
N = 64


def empty(*shape, dtype=dtypes.float):
    return Tensor.empty(*shape, device="NULL", dtype=dtype)


def kernel(*tensors, renderer=CPU, opts=None):
    """The one kernel that realizing `tensors` compiles, linearized by
    `renderer`, with `opts` in place of the heuristic's if given."""
    (ast,) = [c.src[0] for c in Tensor.schedule_linear(*tensors).src if c.op is Ops.CALL and c.src[0].op is Ops.SINK]
    if opts is not None: ast = ast.replace(arg=replace(ast.arg, opts_to_apply=tuple(opts)))
    sink = full_rewrite_to_sink(ast, renderer, optimize=ast.arg is None or not ast.arg.optimized)
    return UOp(Ops.LINEAR, src=tuple(linearize_cleanups(linearize(sink))))


def gemm(dtype=dtypes.float):
    return empty(N, N, dtype=dtype) @ empty(N, N, dtype=dtype)


def self_assign():
    a = empty(1024, 1024, dtype=dtypes.uint8).realize()
    return a.assign(a + a)


def up(axis, amount): return Opt(OptOps.SPLIT, axis, (amount, AxisType.UPCAST))
def local(axis, amount): return Opt(OptOps.SPLIT, axis, (amount, AxisType.LOCAL))


# The kernels of null/test_uops_stats.py
KERNELS = [
    ("add_uint8", lambda: kernel(empty(1024, 1024, dtype=dtypes.uint8) + empty(1024, 1024, dtype=dtypes.uint8))),
    ("add_const_uint8", lambda: kernel(empty(1024, 1024, dtype=dtypes.uint8) + 3)),
    ("add_expanded_uint8", lambda: kernel(empty(1024, 1, dtype=dtypes.uint8).expand(1024, 1024)
                                          + empty(1024, 1024, dtype=dtypes.uint8))),
    ("self_add_uint8", lambda: kernel((a := empty(1024, 1024, dtype=dtypes.uint8)) + a)),
    ("self_add_transposed_uint8", lambda: kernel((a := empty(1024, 1024, dtype=dtypes.uint8)) + a.T)),
    ("self_add_assign_uint8", lambda: kernel(self_assign())),
    ("simple_add", lambda: kernel(empty(100, 100) + empty(100, 100))),
    ("simple_add_sq", lambda: kernel(((a := empty(100, 100)) + (b := empty(100, 100))) * (a + b))),
    ("cat_equal_pieces", lambda: kernel(Tensor.cat(*[empty(256, 128) for _ in range(4)], dim=1))),
    ("cat_unequal_pieces", lambda: kernel(Tensor.cat(*[empty(256, 128) for _ in range(3)], empty(256, 129), dim=1))),
    ("simple_matmul", lambda: kernel(empty(1024, 1024) @ empty(1024, 1024))),
    ("simple_matmul_8192", lambda: kernel(empty(8192, 8192) @ empty(8192, 8192))),
    ("gemm", lambda: kernel(gemm(), opts=[])),
    ("gemm_one_upcasted", lambda: kernel(gemm(), opts=[up(0, 4)])),
    ("gemm_upcasted", lambda: kernel(gemm(), opts=[up(0, 4), up(1, 4), Opt(OptOps.SPLIT, 4, (4, AxisType.UPCAST))])),
    ("gemm_upcasted_locals", lambda: kernel(gemm(), renderer=CUDA, opts=[up(0, 4), up(1, 4), local(0, 4), local(1, 4)])),
    ("gemm_group", lambda: kernel(gemm(), renderer=CUDA, opts=[Opt(OptOps.SPLIT, 2, (4, AxisType.LOCAL))])),
    ("gemm_tc_half", lambda: kernel(gemm(dtypes.half), renderer=CUDA, opts=[Opt(OptOps.TC, 0, (-1, 0, 1))])),
    ("reduce", lambda: kernel(empty(N * N).sum(), opts=[])),
]

n = Variable("n", 1, 64)

SYMBOLIC_KERNELS = [
    ("shrunk_add", lambda: kernel(empty(64, 4)[:n.bind(10)] + 1)),
    ("shrunk_sum", lambda: kernel(empty(64, 4)[:n.bind(10)].sum(axis=0), opts=[])),
    ("shrunk_sum_on_threads", lambda: kernel(empty(64, 256)[:n.bind(10)].sum(axis=0), renderer=CUDA)),
]


def built(kernels): return [(name, make()) for name, make in kernels]


def linears(kernels): return UOp.sink(*[lin for _, lin in built(kernels)])


def count(x, var_vals): return sym_infer(x, var_vals) if isinstance(x, UOp) else x


def variable(lin):
    """The name the kernel `lin` gives its one variable."""
    (name,) = {u.expr for u in lin.src if u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU}
    return name


@graph
def kernels(): return linears(KERNELS)


@table
def estimates():
    rows = []
    for i, (name, lin) in enumerate(built(KERNELS)):
        e, ignoring = Estimates.from_uops(lin.src), Estimates.from_uops(lin.src, ignore_indexing=True)
        var_vals = {}
        rows.append((name, str(i), count(e.ops, var_vals), count(ignoring.ops, var_vals),
                     count(e.lds, var_vals), count(e.mem, var_vals)))
    return ["case", "src", "ops", "ops_ignoring_indexing", "lds", "mem"], rows


@graph
def symbolic_kernels(): return linears(SYMBOLIC_KERNELS)


@table
def symbolic_estimates():
    rows = []
    for i, (name, lin) in enumerate(built(SYMBOLIC_KERNELS)):
        e, ignoring = Estimates.from_uops(lin.src), Estimates.from_uops(lin.src, ignore_indexing=True)
        for value in (1, 10, 64):
            var_vals = {variable(lin): value}
            rows.append((name, str(i), str(value), count(e.ops, var_vals), count(ignoring.ops, var_vals),
                         count(e.lds, var_vals), count(e.mem, var_vals)))
    return ["case", "src", "n", "ops", "ops_ignoring_indexing", "lds", "mem"], rows


# Accesses restated at another data type, as renderers restate a bool access as
# a byte access

param = UOp.param(0, dtypes.bool, 16)
r = UOp.range(16, 0)
store = UOp.param(1, dtypes.float, 16).index(r).store(1.0)

ACCESSES = [
    ("index_of_param", param.index(r), dtypes.uint8),
    ("gated_index_of_param", param.index(r, r < 8), dtypes.uint8),
    ("load_of_param", param.index(r).load(), dtypes.uint8),
    ("index_after_store", UOp.param(1, dtypes.float, 16).after(store).index(r), dtypes.int),
    ("index_of_buffer", UOp.new_buffer("CPU", 16, dtypes.half, 3).index(r), dtypes.ushort),
    ("index_of_local_alloc", UOp.alloc((16,), dtypes.float, slot=2, addrspace=AddrSpace.LOCAL).index(r), dtypes.uint),
    ("index_of_register_alloc", UOp.alloc((4,), dtypes.float, slot=3, addrspace=AddrSpace.REG).index(UOp.const(1)),
     dtypes.int),
    ("index_at_its_own_type", param.index(r), dtypes.bool),
    ("index_of_bitcast_param", UOp.param(4, dtypes.int, 16).bitcast(dtypes.float).index(r), dtypes.uint),
    ("index_of_extern", UOp.extern((16,), dtypes.half, "CPU", "x").index(r), dtypes.ushort),
]


@graph
def accesses(): return UOp.sink(*[u for _, u, _ in ACCESSES])


@table
def restatements(): return ["case", "src", "dtype"], [(name, str(i), dt) for i, (name, _, dt) in enumerate(ACCESSES)]


@graph
def restated(): return UOp.sink(*[with_storage(u, dt) for _, u, dt in ACCESSES])


# The base renderer's data types

@table
def supported_dtypes():
    rows = []
    for emulated in ["", "long", "int64", "double", "half,long", "ulong", ",long,"]:
        with Context(EMULATED_DTYPES=emulated):
            supported = Renderer(Target("CPU")).supported_dtypes()
        rows.append((repr(emulated), " ".join(repr(d) for d in dtypes.all if d in supported)))
    return ["emulated", "supported"], rows


# Compiled programs' signatures

CLANG = Target("CPU", "CLANG", "x86_64,x86-64")
METAL = Target("METAL", "METAL", "Apple9")


def program_renderer(target):
    r = {"CPU": ClangRenderer, "METAL": MetalRenderer}[target.device](target)
    r.compiler = Compiler()
    return r


def elementwise():
    a, b = Tensor.empty(16, device="CPU"), Tensor.empty(16, device="CPU", dtype=dtypes.half)
    (call,) = [c for c in Tensor.schedule_linear(a + b.float()).src if c.op is Ops.CALL and c.src[0].op is Ops.SINK]
    return call.src[0]


def sparse():
    """Buffers in the sparse slots 2 and 7, and a variable."""
    out, inp = UOp.param(2, dtypes.int, 1), UOp.param(7, dtypes.int, 1)
    n = UOp.variable("increment", 0, 100, dtype=dtypes.int)
    return out.index(UOp.const(0, dtypes.int)).store(inp.index(UOp.const(0, dtypes.int)).load() + n) \
        .sink(arg=KernelInfo(name="sparse"))


def scalars():
    """A named buffer and scalars of three widths, under a name to escape."""
    a = UOp.param(0, dtypes.long, 4, name="acc")
    b = UOp.param(1, dtypes.char, 4)
    small = UOp.variable("small", 0, 8, dtype=dtypes.char)
    wide = UOp.variable("wide", 0, 2**40, dtype=dtypes.long)
    mid = UOp.variable("mid", 0, 1000, dtype=dtypes.int)
    r = UOp.range(4, 0)
    value = b.index(r).load().cast(dtypes.long) + small.cast(dtypes.long) + wide + mid.cast(dtypes.long)
    return a.index(r).store(value).end(r).sink(arg=KernelInfo(name="r:scalars 2"))


def interleaved():
    """A variable in slot 1, between the buffers of slots 0 and 2."""
    out, inp = UOp.param(0, dtypes.int, 4), UOp.param(2, dtypes.int, 4)
    n = UOp.variable("n", 0, 100, dtype=dtypes.int)
    n = n.replace(arg=replace(n.arg, slot=1))
    r = UOp.range(4, 0)
    return out.index(r).store(inp.index(r).load() + n).end(r).sink(arg=KernelInfo(name="interleaved"))


def no_buffer_read():
    """A program of one buffer, written only."""
    a = UOp.param(3, dtypes.float, 8)
    r = UOp.range(8, 0)
    return a.index(r).store(r.cast(dtypes.float)).end(r).sink(arg=KernelInfo(name="fill"))


PROGRAMS = {
    "elementwise": (elementwise, CLANG),
    "elementwise_metal": (elementwise, METAL),
    "sparse": (sparse, CLANG),
    "scalars": (scalars, CLANG),
    "interleaved": (interleaved, CLANG),
    "interleaved_metal": (interleaved, METAL),
    "fill": (no_buffer_read, METAL),
}


def program(case):
    make, target = PROGRAMS[case]
    return to_program(make(), program_renderer(target))


@table
def layouts():
    """Where `iter_sig` packs each program's signature from three offsets."""
    rows = []
    for case in PROGRAMS:
        sig = TinyELF.from_program(program(case)).signature
        for offset in (0, 3, 8):
            for position, (at, dt) in enumerate(TinyELF.iter_sig(sig, offset)):
                rows.append((case, offset, position, at, dt))
    return ["program", "offset", "position", "at", "dtype"], rows


def declare(case):
    def fn(): return program(case)
    fn.__name__ = f"{case}_program"
    graph(fn)


for case in PROGRAMS:
    declare(case)
