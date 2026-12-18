"""Goldens of tinygrad/codegen/compile.py: the compilation of the kernels a
schedule calls, and of the call readers of tinygrad/codegen/hcq2.py.

Each program is a `Tensor` program realized on the CPU: `<program>.golden` is
its schedule, as `create_linear` makes it of the exported function, over the
storage and the bound variables the function is given, and
`<program>_compiled.golden` that schedule after `lower_and_compile`, each
kernel compiled for Clang on x86_64. No case compiles: a program's binary is
its source's bytes.

`calls.golden` reads each call of each compiled schedule, by its position in
it, with the schedule's variables: its buffer arguments (`get_call_arg_uops`)
and what it passes each of its program's parameters
(`get_call_kernel_args`), both as the positions of the call's sources, as
variables or as values; the buffers it writes and reads
(`get_call_outs_ins`); its name (`get_call_name`, in colour, with the schedule's
variables); and its cost (`estimate_uop`), with the schedule's variables. The
Hcq2 suite reads it with these goldens' compiled schedules.
"""

from golden import graph, table
from tinygrad import Tensor, Variable, dtypes
from tinygrad.renderer import Compiler
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import DEV, Context
from tinygrad.uop.ops import KernelInfo, Ops, UOp, sym_infer
import tinygrad.codegen.compile as compiler
import tinygrad.codegen.hcq2 as hcq2

DEV.value = "CPU::x86_64,x86-64"
Compiler.compile_cached = lambda self, src: src.encode()
# Workers compile in processes of their own, with tinygrad's compilers.
compiler.get_worker_pool = lambda: None


def scheduled(program):
    """The schedule that realizing the tensors of `program()` runs, its storage
    numbered as `compile_linear` numbers it and its externs bound, and the value
    of each variable it is given."""
    first, *rest = tensors if isinstance(tensors := program(), tuple) else (tensors,)
    linear, externs = first.linear_with_externs(*rest)
    given = {x.as_extern(i): x for i, x in enumerate(externs)}
    linear = compiler.canonical_alloc_slots(linear).substitute(given, walk=True)
    return linear, {x.expr: x.arg.val for x in externs if x.is_bound_var}


def empty(*shape, dtype=dtypes.float, device=None): return Tensor.empty(*shape, dtype=dtype, device=device)


def add_one(C, A):
    C, A = C.flatten(), A.flatten()
    i = UOp.range(A.numel(), 0)
    return C[i].store(A[i] + 1).end(i).sink(arg=KernelInfo(name=f"add_one_{A.numel()}"))


def add_n(C, n, B):
    C, B = C.flatten(), B.flatten()
    i = UOp.range(C.numel(), 0)
    return C[i].store(B[i] + n).end(i).sink(arg=KernelInfo(name="add_n"))


def custom_kernel_scalar():
    """A variable passed between two buffers (runtime/test_custom_kernel.py,
    test_scalar_arg_any_position)."""
    n = Tensor(Variable("n", 0, 100, dtype=dtypes.int32).bind(5))
    return Tensor.custom_kernel(empty(4, dtype=dtypes.int32), n, empty(4, dtype=dtypes.int32), fxn=add_n)[0] + 1


def precompiled_scalar():
    x = empty(3, dtype=dtypes.int32)
    scalar = UOp.param(1, x.dtype, addrspace=AddrSpace.ALU)
    bound = Variable("v", 1, 8, dtype=x.dtype).bind(3)
    out, = UOp.call_with_outputs((x.uop.param_like(0) * scalar,), x.uop, bound, precompile=True)
    return Tensor(out)


PROGRAMS = {
    "add": lambda: empty(4, 4) + empty(4, 4),
    "sum": lambda: empty(4, 8).sum(1),
    "two_outputs": lambda: (lambda x: (x + 1, x * 2))(empty(4, 4)),
    "assign": lambda: (lambda a: a.assign(a + 1))(empty(4, 4).contiguous()),
    "custom_kernel": lambda: Tensor.custom_kernel(empty(4, 4), empty(4, 4) * 2, fxn=add_one)[0] + 1,
    "custom_kernel_scalar": custom_kernel_scalar,
    "precompiled_scalar": precompiled_scalar,
    "copy": lambda: empty(4, 4).to("CPU:1") * 2,
    "copy_view": lambda: empty(8, 8)[2:6].to("CPU:1") + 1,
    "copy_big": lambda: empty(1 << 20, dtype=dtypes.uint8).to("CPU:1") + 1,
    "copy_variable": lambda: empty(10)[:Variable("v", 1, 10).bind(3)].to("CPU:1") + 1,
    "variable_shrink": lambda: empty(10)[:Variable("v", 1, 10).bind(3)] * 2,
    "variable_two": lambda: (empty(10)[:Variable("v", 1, 10).bind(4)] * 2,
                             empty(10)[:Variable("w", 1, 10).bind(7)] + 1),
}


def compiled(name): return compiler.lower_and_compile(scheduled(PROGRAMS[name])[0])


def position(call, u):
    """`u` as the position of a source of `call`, or as its value."""
    return f"%{call.src.index(u)}" if u in call.src else str(u.arg)


def sym(x, var_vals): return str(sym_infer(x, var_vals))


def kernel_arg(call, a):
    """A kernel argument: a buffer's address as its position in `call`, a
    variable by its name, a bound value by its value."""
    while a.op is Ops.CAST: a = a.src[0]
    if a.op is Ops.GETADDR: return position(call, a.src[0])
    return a.arg.name if a.op is Ops.PARAM else str(a.arg)


def call_row(program, i, call, var_vals):
    bufs = hcq2.get_call_arg_uops(call)
    ast = call.body
    args = hcq2.get_call_kernel_args(call, ast, None) if ast.op is Ops.PROGRAM else []
    outs, ins = hcq2.get_call_outs_ins(call)
    with Context(NO_COLOR=0): name = hcq2.get_call_name(call, var_vals)
    e = hcq2.estimate_uop(call)
    return (program, str(i), " ".join(f"{k}={v}" for k, v in sorted(var_vals.items())) or "-", " ".join(position(call, b) for b in bufs) or "-",
            " ".join(kernel_arg(call, a) for a in args) or "-",
            " ".join(map(str, outs)) or "-", " ".join(map(str, ins)) or "-",
            name, sym(e.ops, var_vals), sym(e.lds, var_vals), sym(e.mem, var_vals))


def declare(name):
    def schedule(): return scheduled(PROGRAMS[name])[0]
    def compiled_schedule(): return compiled(name)
    schedule.__name__, compiled_schedule.__name__ = name, f"{name}_compiled"
    graph(schedule)
    graph(compiled_schedule)


for name in PROGRAMS: declare(name)


@table
def calls():
    rows = []
    for program in PROGRAMS:
        linear, var_vals = scheduled(PROGRAMS[program])
        for i, call in enumerate(compiler.lower_and_compile(linear).src):
            rows.append(call_row(program, i, call, var_vals))
    return ["program", "call", "var_vals", "bufs", "args", "outs", "ins", "name", "ops", "lds", "mem"], rows
