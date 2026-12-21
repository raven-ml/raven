"""Goldens of tinygrad/codegen/__init__.py: schedules of tensor programs.

Recorded programs: `<program>.golden` is the sink of the stores that realizing
the tensors of a `Tensor` program on the CPU exports (`Tensor.export`), and
`<program>_linear.golden` the schedule `create_linear` makes of the exported
function, over its externs, the storage it allocates placed in arenas.
`<program>_kernels.golden` is a kernel graph that scheduling hands to
`create_schedule`, and `<program>_schedule.golden` what it returns; a program
that schedules several kernel graphs records the later ones as
`<program>_kernels_<n>.golden` and `<program>_schedule_<n>.golden`.
`var_vals.golden` is the value of each variable that each program's function is
given. `arguments.golden` is, for each kernel graph, the value of
each scalar it is given, by slot: the function's externs, or the scalar
arguments of the call whose body it is.
"""

import sys

from golden import attempt, forked, graph, table
from tinygrad import Tensor, Variable, dtypes, function
from tinygrad.dtype import AddrSpace, Invalid
from tinygrad.helpers import DEV, SCACHE
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, StageOpts, UOp, uopfunc
from tinygrad.codegen import create_linear
import tinygrad.codegen
import tinygrad.tensor

DEV.value = "CPU"
# each program's bodies are scheduled in it, once each
SCACHE.value = 1
DISK = "DISK:/tmp/tolk-schedule"


def scheduled(program):
    """The (big sink, linear, var_vals) of the last schedule that realizing
    the tensors of `program()` makes, and the (input, output, arguments) of
    each `create_schedule` it runs, `arguments` the value of each scalar the
    input is given, by slot."""
    exports, schedules = [], []
    tinygrad.codegen.schedule_cache.clear()
    rewrite, schedule = tinygrad.tensor.graph_rewrite, tinygrad.codegen.create_schedule

    def capture_export(sink, *args, **kwargs):
        out = rewrite(sink, *args, **kwargs)
        # an assign to a disk is realized as it is made, and leaves the tensors' own export no store
        if kwargs.get("name") == "export" and sink.src: exports.append((sink, out, kwargs["ctx"].externs))
        return out

    def values(): return {x.arg.slot: b.arg.val for b, x in exports[-1][2].items() if b.is_bound_var}

    def capture_schedule(sink):
        out = schedule(sink)
        # the call lower_sink_to_linear lowers: the schedule's own takes views alone, and its body reads the externs
        args = sys._getframe(1).f_locals["call"].src[1:]
        scalars = [(k, b) for k, b in enumerate(args) if b.addrspace is AddrSpace.ALU]
        scalars = scalars or [(u.arg.slot, u) for u in sink.toposort() if u.op is Ops.EXTERN and u.addrspace is AddrSpace.ALU]
        schedules.append((sink, out, sorted((k, values()[b.arg.slot]) for k, b in scalars if b.op is Ops.EXTERN)))
        return out

    tinygrad.tensor.graph_rewrite, tinygrad.codegen.create_schedule = capture_export, capture_schedule
    try:
        first, *rest = tensors if isinstance(tensors := program(), tuple) else (tensors,)
        first.linear_with_externs(*rest)
    finally:
        tinygrad.tensor.graph_rewrite, tinygrad.codegen.create_schedule = rewrite, schedule
    sink, fn, externs = exports[-1]
    linear = create_linear(fn)
    var_vals = {x.expr: x.arg.val for x in externs if x.is_bound_var}
    return (sink, linear, var_vals), schedules


def empty(*shape, dtype=dtypes.float, device=None): return Tensor.empty(*shape, dtype=dtype, device=device)


def add_one(C, A):
    C, A = C.flatten(), A.flatten()
    i = UOp.range(A.numel(), 0)
    return C[i].store(A[i] + 1).end(i).sink(arg=KernelInfo(name=f"add_one_{A.numel()}"))


def add_n(C, n, A):
    C, A = C.flatten(), A.flatten()
    i = UOp.range(A.numel(), 0)
    return C[i].store(A[i] + n).end(i).sink(arg=KernelInfo(name=f"add_n_{A.numel()}"))


def custom_kernel_scalar():
    """A variable passed between two buffers (runtime/test_custom_kernel.py,
    test_scalar_arg_any_position), on CPU:1, which the engine's tests place on
    each GPU."""
    n = Tensor(Variable("n", 0, 100, dtype=dtypes.int32).bind(5), device="CPU:1")
    a = empty(4, dtype=dtypes.int32, device="CPU:1") * 2
    return Tensor.custom_kernel(empty(4, dtype=dtypes.int32, device="CPU:1"), n, a, fxn=add_n)[0] + 1


def store_split_by_n(D, N):
    a, b = UOp.range(2, 0), UOp.range(4, 1)
    i = a * 4 + b
    return D[i].store((i % 2 + N).cast(dtypes.int)).end(a, b).sink(arg=KernelInfo(name="store_split_by_n"))


def custom_kernel_variable_arg():
    """A kernel of a buffer and a variable, which is no copy between devices
    (runtime/test_custom_kernel.py, test_variable_arg_is_not_copy)."""
    n = Tensor(Variable("n", 1, 8, dtype=dtypes.int32).bind(2))
    return Tensor.custom_kernel(empty(8, dtype=dtypes.int32), n, fxn=store_split_by_n)[0] + 1


def read_stage(direct):
    """A function, a sink without kernel information, that stages a range and
    reads the stage at a constant, directly or as the index of a table
    (runtime/test_custom_kernel.py, test_explicit_stage_scalar_index): the
    stage is storage, read as it is."""
    def kernel(out):
        r = UOp.range(4, 0, AxisType.LOOP, dtype=dtypes.int32)
        v = r.stage(r, arg=StageOpts("CPU")).index(2).load()
        table = UOp.stack(*[UOp.const(x, dtypes.int32) for x in (10, 20, 30, 40)])
        return out.index(0).store(v if direct else table.index(v)).sink()
    return lambda: empty(1, dtype=dtypes.int32).custom_kernel(fxn=kernel)[0] + 1


def reduce_axis_and_range():
    """A function whose sum pops A's axis and loops a range of its own
    (runtime/test_custom_kernel.py, test_reduce_axis_and_range): 3 times A's
    sum."""
    def kernel(C, A): return C[0].store(A.reduce(UOp.range(3, 0), arg=(Ops.ADD, 1))).sink()
    return Tensor.custom_kernel(empty(1, dtype=dtypes.int32), empty(2, dtype=dtypes.int32), fxn=kernel)[0] + 1


def reduce_singleton_axis_and_range():
    """A sum of a tensor's axes, the last of one element, and of a range
    (test_reduce_singleton_axis_and_range): 3 times the tensor's sum."""
    return Tensor(empty(2, 1, dtype=dtypes.int32).uop.reduce(UOp.range(3, 0), arg=(Ops.ADD, 2))) + 1


def stage_padded_slice():
    """A function storing a stage of a padded range, a row per step
    (test_explicit_stage_padded_slice): [[0, 0, 0, 0], [0, 1, 1, 0]]."""
    def kernel(out):
        r = UOp.range(2, 0, AxisType.LOOP)
        return out.store(r.expand(2).pad((1, 1)).stage(r, arg=StageOpts("CPU"))).sink()
    return empty(2, 4, dtype=dtypes.int32).custom_kernel(fxn=kernel)[0] + 1


def stage_in_registers(free_range):
    """A function staging a value in registers, over a range its store does not
    read or over none (test_explicit_stage_free_range_reg,
    test_explicit_stage_no_range_reg): [2, 12, 22], or [1, 11, 21]."""
    def kernel(out):
        i = UOp.range(3, 0, AxisType.LOOP)
        if free_range:
            j = UOp.range(4, 1, AxisType.LOOP)
            v = (i*10+j).cast(dtypes.int).stage(j, arg=StageOpts(None, AddrSpace.REG)).index(2)
        else: v = (i*10).cast(dtypes.int).stage(arg=StageOpts(None, AddrSpace.REG))+1
        return out[i].store(v).end(i).sink()
    return lambda: empty(3, dtype=dtypes.int32).custom_kernel(fxn=kernel)[0] + 1


def after_sum():
    """A value ordered after a sum it does not read (runtime/test_schedule.py,
    test_reduce_order_dependency): the sum plus c[0]."""
    a, c = empty(2, dtype=dtypes.int32), empty(1, dtype=dtypes.int32)
    s = a.sum()
    return s + Tensor(c.uop.after(s.uop))[0]


def assign_reads_behind_other_after():
    # an assign whose value reads a buffer after that buffer's own assign,
    # which read the destination: the value waits on the other assign, not on
    # the destination's state (runtime/test_assign.py,
    # test_assign_reads_behind_other_after)
    a, b = empty(2), empty(2)
    b.assign(a + 1)
    return a.assign(b.sum().expand(2)), b


def add_first_n(n, C, A):
    C, A = C.flatten(), A.flatten()
    i = UOp.range(A.numel(), 0)
    return C[i].store(A[i] + n).end(i).sink(arg=KernelInfo(name=f"add_first_n_{A.numel()}"))


def custom_kernel_scalar_first():
    """The variable in slot 0, before the buffers (test_scalar_arg_any_position
    and test_scalar_arg_first_other_device), on CPU:1."""
    n = Tensor(Variable("n", 0, 100, dtype=dtypes.int32).bind(5), device="CPU:1")
    a = empty(4, dtype=dtypes.int32, device="CPU:1") * 2
    return Tensor.custom_kernel(n, empty(4, dtype=dtypes.int32, device="CPU:1"), a, fxn=add_first_n)[1] + 1


def custom_kernel_scalar_with_other_variable():
    """A kernel of another variable realized beside the custom kernel's
    (test_scalar_arg_with_other_variable), on CPU:1."""
    m = Variable("m", 0, 100, dtype=dtypes.int32).bind(70)
    other = (empty(4, dtype=dtypes.int32, device="CPU:1") + Tensor(m, device="CPU:1")).contiguous()
    return other, custom_kernel_scalar()


def add_ignoring_first(C, A, B, n):
    C, B = C.flatten(), B.flatten()
    k = UOp.variable("k", 0, 100, dtype=dtypes.int32)
    i = UOp.range(C.numel(), 0)
    return C[i].store(B[i] + n + k).end(i).sink(arg=KernelInfo(name=f"ignore_first_var_{C.numel()}"))


def custom_kernel_unused_then_variable():
    """A kernel that ignores its second buffer, takes a variable last and reads
    one of its own, which the run binds (test_unused_arg_then_var), on CPU:1."""
    n = Tensor(Variable("n", 0, 100, dtype=dtypes.int32).bind(5), device="CPU:1")
    srcs = (empty(4, dtype=dtypes.int32, device="CPU:1"), empty(4, dtype=dtypes.int32, device="CPU:1"),
            empty(4, dtype=dtypes.int32, device="CPU:1") * 2, n)
    return Tensor.custom_kernel(*srcs, fxn=add_ignoring_first)[0] + 1


def assign_shifted_contiguous():
    """A run of a buffer plus the run one element before it, stored first
    (runtime/test_assign.py, test_overlapping_shrink_assignment_contiguous)."""
    a = empty(6, dtype=dtypes.int32).contiguous()
    a[1:] += a[:-1].contiguous()
    return a


def setitem_overlapping_slice():
    """A run of a buffer stored over the run one element before it, through
    storage of the run's size (runtime/test_schedule.py,
    test_setitem_overlapping_slice_temp_size)."""
    a = empty(128).contiguous()
    a[10:14] = a[11:15]
    return a


def setitem_after_assign():
    """A store into a view of a buffer an assign has written
    (runtime/test_setitem.py, test_setitem_view_after_assign)."""
    t = empty(4).contiguous()
    t += 1
    t[1:3][0] = 5
    return t


def pad_inlined_stage():
    """A pad of a selection by a sum of an arange, over whose padding the
    storage is not read (runtime/test_rangeify.py, test_pad_inlined_stage)."""
    x = ((empty(2, dtype=dtypes.int32) + Tensor.arange(2)) == 7).where(0, 1).pad((1, 0)).expand(2, 3)
    return empty(2, 3, dtype=dtypes.int32).contiguous().assign(x)


def precompiled_symbolic():
    """A function of a symbolic shape, compiled on its own, that returns two
    values (runtime/test_call.py, test_precompile_symbolic_shape_multi_output)."""
    @function(precompile=True)
    def f(x): return x, x
    x, y = f(empty(1, 4)[:, :Variable("sz", 1, 4).bind(3)])
    return x + y


def custom_kernel_both_outputs():
    """A kernel that stores one of its tensors into the other, both realized
    (runtime/test_custom_kernel.py, test_read_only_output_after_store)."""
    return tuple(empty(2, dtype=dtypes.int32).custom_kernel(empty(2, dtype=dtypes.int32), fxn=lambda d, s: d.store(s).sink()))


def custom_kernel_captured_scalar():
    """A kernel whose call captures a bound variable (runtime/test_call.py,
    test_nested_call_captured_scalar): the input plus 3."""
    v = Variable("v", 1, 4, dtypes.int).bind(3)

    @uopfunc
    def add_v(out, x):
        i = UOp.range(x.numel(), 0)
        return out[i].store(x[i] + v).end(i).sink()
    def kernel(out, x): return add_v(out, x).sink(arg=KernelInfo(name="add_v_kernel"))
    return Tensor.custom_kernel(empty(2, dtype=dtypes.int32), empty(2, dtype=dtypes.int32), fxn=kernel)[0]


def read_then_overwrite():
    # a value reads a buffer that an assign then overwrites
    a = empty(8).contiguous()
    b = a * 2
    a.assign(empty(8) + 1)
    return b, a


def read_join_of_assigned():
    # a value reads x, assigned after a chain of three kernels, through a join after y's assign
    x, y, t = empty(4).contiguous(), empty(4).contiguous(), empty(4).contiguous()
    y.assign(y * 2)
    q = t
    for _ in range(3): q = (q.sum().reshape(1).expand(4) * 0.5).contiguous()
    x.assign(x + q)
    return Tensor(x.uop.after(y.uop)) * 2, y


def stage_of_overwritten():
    # a stage of a run of a buffer, read after the buffer is overwritten
    x = empty(4).contiguous()
    lo = x[0:2].contiguous()
    x.assign(x * 2 + 7)
    return lo + (x * 3).contiguous()[0:2], x


def copy_of_overwritten():
    # a copy of a run of a buffer to another device, read after the buffer is overwritten
    x = empty(4).contiguous()
    lo = x[0:2].to("CPU:1")
    x.assign(x * 2 + 7)
    return lo + (x * 3).contiguous()[0:2].to("CPU:1"), x


def after_older_write():
    """A state after a write, then after a kernel the state under it already
    follows (runtime/test_after.py, test_older_dependency_preserves_selected_state):
    its reader reads the write, 2."""
    x = empty(1).uop
    first = x.store(1)
    a = x.after(first)
    second = a.store((Tensor(a) + 1).contiguous().uop)
    return Tensor(a.after(second).after(first)) + 0


def readers_after_older_write():
    """Two readers of a written state, one through an after of a kernel that
    state already follows (test_shared_readers_after_older_dependency): both
    read 2. The second reads it twice: tolk runs two calls of one element
    each as one call, which tinygrad does not."""
    x = empty(1).uop
    first = x.store(1)
    a = x.after(first)
    y = a.after(a.store(2))
    return Tensor(y) + 0, Tensor(y.after(first)).expand(2) + 0


def write_over_written():
    """A write listed over a state whose kernel stores into the state after it
    (runtime/test_after.py, test_write_into_newer_state_allowed): 2 and 1."""
    x = empty(1).uop
    a = x.after(x.store(1))
    return Tensor(x.after(a.store(2))) + 0, Tensor(a) + 0


def after_part_of_older_write():
    """A state after one of the kernels of a write under it, which writes nothing
    over it (test_shared_readers_after_older_dependency's rule): 3 and 3."""
    x = empty(2).uop
    k1, k2 = x[:1].store(1), x[1:].store(2)
    a = x.after(k1, k2)
    y = a.after(a.store(3))
    return Tensor(y.after(k1)) + 0


def after_older_and_new_write():
    """A state after a kernel under it and a new write: the new write alone is
    over the state, which its reader reads first. 3 and 4."""
    x = empty(1).uop
    k1 = x.store(1)
    a = x.after(k1)
    y = a.after(a.store(3))
    k4 = y.store(4)
    return Tensor(y) + 0, Tensor(y.after(k1, k4)) + 0


def call_given_one_state_twice():
    # a precompiled call storing the reverse of its parameter 1 into its parameter 0, given one buffer at both
    a = empty(4).contiguous()
    body = UOp.sink(a.uop.param_like(0).store(Tensor(a.uop.param_like(1)).flip(0).uop))
    return Tensor(a.uop.after(body.call(a.uop, a.uop, precompile=True)))


def setitem():
    t = empty(8, 8).contiguous()
    t[2:4] = 1.0
    return t


def precompiled_function():
    @function(precompile=True)
    def f(a): return (a * 2 + 1).sum(0)
    return f(empty(4, 4)) + 1


def chained_functions():
    # one body scheduled three times, with call-local storage of its own
    @function(precompile=True)
    def f(x): return (x + 1).clone() + (x + 2).clone()
    return f(f(f(empty(4))))


def precompiled_scalar():
    # a precompiled call of a buffer and a bound variable
    x = empty(3, dtype=dtypes.int32)
    scalar = UOp.param(1, x.dtype, addrspace=AddrSpace.ALU)
    bound = Variable("v", 1, 8, dtype=x.dtype).bind(3)
    out, = UOp.call_with_outputs((x.uop.param_like(0) * scalar,), x.uop, bound, precompile=True)
    return Tensor(out)


def inline_function():
    @function
    def f(a, b): return a * 2 + b
    return f(empty(4, 8), empty(4, 8)).sum(1)


PROGRAMS = {
    "add": lambda: empty(4, 4) + empty(4, 4),
    "sum": lambda: empty(4, 8).sum(1),
    "matmul": lambda: empty(4, 8) @ empty(8, 3),
    "double_matmul": lambda: empty(16, 16) @ empty(16, 16) @ empty(16, 16),
    "softmax": lambda: empty(4, 8).softmax(-1),
    "layernorm": lambda: empty(4, 8).layernorm(),
    "attention": lambda: empty(2, 2, 8, 4).scaled_dot_product_attention(empty(2, 2, 8, 4), empty(2, 2, 8, 4)),
    "conv": lambda: empty(1, 2, 8, 8).conv2d(empty(3, 2, 3, 3)),
    "cat": lambda: Tensor.cat(empty(2, 4), empty(3, 4)),
    # integer divisions on a pad's padding, which reads zeros
    "pad_idiv": lambda: (lambda a, b: (a.div(b, rounding_mode="trunc") + a % b).pad(((1, 1),)).contiguous())(
        empty(10, dtype=dtypes.int32), empty(10, dtype=dtypes.int32)),
    # a divisor bounded away from 0, stored: the padding loads its buffer
    "pad_idiv_stored": lambda: (lambda a, b: a.div(b.maximum(1).contiguous(), rounding_mode="trunc").pad(((1, 1),))
                                .contiguous())(empty(10, dtype=dtypes.int32), empty(10, dtype=dtypes.int32)),
    # a quotient padded twice, the outer pad as wide as the host's upcast
    "pad_idiv_nested": lambda: (lambda a, b: (a.div(b, rounding_mode="trunc").pad(((1, 1),)) + 1).pad(((8, 8),))
                                .contiguous())(empty(38, dtype=dtypes.int32), empty(38, dtype=dtypes.int32)),
    # a quotient shrunk, then padded
    "pad_idiv_shrunk": lambda: (lambda a, b: a.div(b, rounding_mode="trunc")[1:].pad(((1, 1),)).contiguous())(
        empty(11, dtype=dtypes.int32), empty(11, dtype=dtypes.int32)),
    "sort": lambda: empty(8).sort()[0],
    "embedding": lambda: empty(10, 4)[Tensor([1, 2, 3], dtype="int")],
    "split_sum": lambda: empty(65536).sum(),
    "two_outputs": lambda: (lambda x: (x + 1, x * 2))(empty(4, 4)),
    "reduce_multiple_paths": lambda: (lambda a: (a.sum().exp2(), a.sum() + a.sum().exp2()))(empty(4, 4)),
    # stores into storage, and the order of reads and writes
    "contiguous": lambda: (empty(4, 4) + 1).contiguous().sum(0),
    "assign": lambda: empty(4, 4).assign(empty(4, 4) + 1),
    "assign_permuted_self": lambda: (lambda a: a.assign(a.permute(1, 0) + 1))(empty(4, 4).contiguous()),
    # stores whose value reads the destination at other indices, as runtime/test_assign.py's *_from_self
    "assign_flipped_from_self": lambda: (lambda a: a.flip(0).assign(a))(empty(3, dtype=dtypes.int32).contiguous()),
    "add_row_from_self": lambda: (lambda a: a.assign(a + a[0]))(empty(3, 2, dtype=dtypes.int32).contiguous()),
    "roll_from_self": lambda: (lambda a: a.assign(a.roll(1, 0)))(empty(2, 2, dtype=dtypes.int32).contiguous()),
    # selections that no lane, or one lane, takes, as runtime/test_arange.py's test_index_collapse_no_valid_lane
    "select_no_lane": lambda: (lambda x: ((x * x) == 2.).where(empty(4), 0.).sum())(Tensor.arange(4).cast(dtypes.float32)),
    "select_one_lane": lambda: (lambda x: ((x * x) == 1.).where(empty(4), 0.).sum())(Tensor.arange(4).cast(dtypes.float32)),
    "select_no_lane_rows": lambda: (lambda x: ((x * x) == 2.).reshape(2, 2).where(empty(4).reshape(2, 2), 0.).sum(axis=1))(
        Tensor.arange(4).cast(dtypes.float32)),
    "assign_reads_behind_other_after": assign_reads_behind_other_after,
    "read_then_overwrite": read_then_overwrite,
    "read_join_of_assigned": read_join_of_assigned,
    "stage_of_overwritten": stage_of_overwritten,
    "call_given_one_state_twice": call_given_one_state_twice,
    "after_older_write": after_older_write,
    "readers_after_older_write": readers_after_older_write,
    "write_over_written": write_over_written,
    "after_part_of_older_write": after_part_of_older_write,
    "after_older_and_new_write": after_older_and_new_write,
    "copy_of_overwritten": copy_of_overwritten,
    "assign_shifted_contiguous": assign_shifted_contiguous,
    "setitem_overlapping_slice": setitem_overlapping_slice,
    "setitem_after_assign": setitem_after_assign,
    # a value that reads its destination through a pad (runtime/test_schedule.py, test_setitem_padded_sched)
    "assign_padded_self": lambda: (lambda a: a.assign(a + a.shrink_to(4, 1).pad_to(4, 4)))(
        empty(4, 4, dtype=dtypes.int32).contiguous()),
    "pad_inlined_stage": pad_inlined_stage,
    # a weak integer stored at a type that holds its bounds (runtime/test_dtype_weak.py,
    # test_broadcast_weakint_keeps_width)
    "wide_weak_broadcast": lambda: empty(2, dtype=dtypes.int32).sum(keepdim=True).bool().where(2**33, 0).expand(2).clone("CPU"),
    "setitem": setitem,
    "assign_bitcast": lambda: empty(4, dtype=dtypes.uint32).contiguous().bitcast(dtypes.float).assign(empty(4) + 1),
    "clone": lambda: empty(4).clone(),
    "full_invalid": lambda: Tensor.full((4,), Invalid, dtype=dtypes.float),
    # calls
    "custom_kernel": lambda: Tensor.custom_kernel(empty(4, 4), empty(4, 4) * 2, fxn=add_one)[0] + 1,
    "custom_kernel_scalar": custom_kernel_scalar,
    "custom_kernel_variable_arg": custom_kernel_variable_arg,
    "custom_kernel_scalar_first": custom_kernel_scalar_first,
    "custom_kernel_scalar_with_other_variable": custom_kernel_scalar_with_other_variable,
    "custom_kernel_unused_then_variable": custom_kernel_unused_then_variable,
    "custom_kernel_stage": read_stage(True),
    "custom_kernel_stage_table": read_stage(False),
    "reduce_axis_and_range": reduce_axis_and_range,
    "reduce_singleton_axis_and_range": reduce_singleton_axis_and_range,
    "stage_padded_slice": stage_padded_slice,
    "stage_free_range_reg": stage_in_registers(True),
    "stage_no_range_reg": stage_in_registers(False),
    "custom_kernel_both_outputs": custom_kernel_both_outputs,
    "custom_kernel_captured_scalar": custom_kernel_captured_scalar,
    "after_sum": after_sum,
    "inline_function": inline_function,
    "precompiled_function": precompiled_function,
    "chained_functions": chained_functions,
    "precompiled_scalar": precompiled_scalar,
    "precompiled_symbolic": precompiled_symbolic,
    # copies
    "copy": lambda: empty(4, 4).to("CPU:1") * 2,
    "copy_computed": lambda: (empty(4, 4) + 1).to("CPU:1"),
    "copy_view": lambda: empty(8, 8)[2:6].to("CPU:1") + 1,
    "copy_one": lambda: empty(1).to("CPU:1") * 2,
    "disk_to": lambda: empty(64, dtype=dtypes.uint8, device=DISK).to("CPU") + 1,
    "disk_view_to": lambda: empty(64, dtype=dtypes.uint8, device=DISK)[8:24].to("CPU") + 1,
    "disk_store": lambda: empty(16, dtype=dtypes.uint8, device=DISK).assign(empty(16, dtype=dtypes.uint8).to(DISK)),
    # variables
    "variable_shrink": lambda: empty(10)[:Variable("v", 1, 10).bind(3)] * 2,
    "variable_reduce": lambda: empty(10, 4)[:Variable("v", 1, 10).bind(5)].sum(0),
    "variable_two": lambda: (empty(10)[:Variable("v", 1, 10).bind(4)] * 2,
                             empty(10)[:Variable("w", 1, 10).bind(7)] + 1),
    "variable_same": lambda: (lambda v: (empty(10)[:v] * 2, empty(10, 2)[:v].sum(1)))(Variable("v", 1, 10).bind(4)),
    "variable_offset": lambda: (lambda v: empty(10)[v:v + 3] * 2)(Variable("i", 0, 7).bind(2)),
    # a variable that folds away before any kernel reads it
    "variable_unused": lambda: empty(4, dtype=dtypes.int32) + Tensor(Variable("v", 1, 10).bind(3)) * 0,
}


def words(pairs): return " ".join(f"{k}={v}" for k, v in pairs) or "-"


# Programs the engine's suite runs, and no suite schedules stage by stage: they
# are recorded as they are.
RUN_ONLY = {"custom_kernel_scalar", "custom_kernel_scalar_first", "custom_kernel_scalar_with_other_variable",
            "custom_kernel_unused_then_variable", "pad_idiv", "pad_idiv_stored", "pad_idiv_nested", "pad_idiv_shrunk"}
# Stages tolk has no counterpart of: it runs after_part_of_older_write's two
# stores as one launch, and refuses write_over_written's kernel graph alone.
WITHOUT_COUNTERPART = {"after_part_of_older_write_linear", "write_over_written_schedule"}


def declare(name, program):
    def summary():
        (_, _, var_vals), schedules = scheduled(program)
        return sorted(var_vals.items()), [arguments for _, _, arguments in schedules]
    var_vals, arguments = forked(summary)
    def big(): return scheduled(program)[0][0]
    def linear(): return scheduled(program)[0][1]
    big.__name__, linear.__name__ = name, f"{name}_linear"
    graph(big)
    if name in RUN_ONLY: return (name, words(var_vals)), []
    if linear.__name__ not in WITHOUT_COUNTERPART: graph(linear)
    graphs = []
    for n, args in enumerate(arguments):
        suffix = "" if n == 0 else f"_{n}"
        def kernels(n=n): return scheduled(program)[1][n][0]
        def schedule(n=n): return scheduled(program)[1][n][1]
        kernels.__name__, schedule.__name__ = f"{name}_kernels{suffix}", f"{name}_schedule{suffix}"
        graph(kernels)
        if schedule.__name__ not in WITHOUT_COUNTERPART: graph(schedule)
        graphs.append((kernels.__name__, words(args)))
    return (name, words(var_vals)), graphs


DECLARED = [row for name, program in PROGRAMS.items() if (row := attempt(name, lambda: declare(name, program)))]


@table
def var_vals():
    return ["program", "var_vals"], [row for row, _ in DECLARED]


@table
def arguments():
    return ["graph", "arguments"], [row for _, graphs in DECLARED for row in graphs]
