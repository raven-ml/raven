"""Goldens of tinygrad/codegen/memory.py: memory planning.

For each case, `<case>.golden` is a schedule, a LINEAR of calls, and
`<case>_planned.golden` what `memory_plan_rewrite` makes of it. The storage a
schedule allocates is ALLOCs, and the buffers it is given, which it holds, are
BUFFERs. Synthetic schedules are those of tinygrad's test_memory_planner.py,
calls of buffers or copies between two, and random ones; real schedules are
those `create_linear` plans for `Tensor` programs on CPU devices.
`<case>_debug.golden` is what planning prints at DEBUG=1.
"""

import contextlib
import io
import random

from golden import graph, text
from tinygrad import Tensor, dtypes
from tinygrad.helpers import DEV, Context
from tinygrad.uop.ops import Ops, UOp
import tinygrad.codegen
from tinygrad.codegen.memory import memory_plan_rewrite

DEV.value = "CPU"


def synthetic(lists, copies=(), held=(), sizes=None, device="CPU"):
    """The schedule of a call per list of buffer numbers, a copy from the second
    to the first where the list is in `copies`, which allocates the buffers that
    are not in `held`."""
    bufs = {}

    def buf(i):
        if i not in bufs:
            size, dtype = (sizes or {}).get(i, 16), dtypes.int8 if i % 3 else dtypes.float
            bufs[i] = UOp.new_buffer(device, size, dtype) if i in held else UOp.alloc((size,), dtype, device=device)
        return bufs[i]

    calls = []
    for l in lists:
        bs = [buf(i) for i in l]
        if tuple(l) not in copies:
            calls.append(UOp.sink(*bs).call(*bs))
            continue
        # A copy moves the elements both buffers hold.
        n = min(b.max_numel() for b in bs)
        dst, src = (b.shrink(((0, n),)) for b in bs)
        calls.append(dst.store_call(src))
    return UOp(Ops.LINEAR, src=tuple(calls))


def chain():
    lists = [l for i in range(6) for l in ([2 * i + 1, 0], [2 * i + 2, 2 * i + 1])] + [[100]]
    return synthetic(lists, copies={(2 * i + 1, 0) for i in range(6)}, held=(0, 100))


def randomly(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 30)
    lists = [rng.sample(range(n), rng.randint(1, min(4, n))) for _ in range(rng.randint(2, 25))]
    sizes = {i: rng.choice([1, 16, 255, 256, 257, 1000, 4096, 65536, 1 << 20, rng.randint(1, 1 << 22)]) for i in range(n)}
    copies = {tuple(l) for l in lists if len(l) == 2 and rng.random() < 0.4}
    held = tuple(i for i in range(n) if rng.random() < 0.15)
    return synthetic(lists, copies=copies, held=held, sizes=sizes)


def planned(program):
    """The schedule that `create_linear` plans for `program()`."""
    seen, plan = [], tinygrad.codegen.memory_plan_rewrite

    def capture(linear):
        seen.append(linear)
        return plan(linear)

    tinygrad.codegen.memory_plan_rewrite = capture
    try:
        program().schedule_linear()
    finally:
        tinygrad.codegen.memory_plan_rewrite = plan
    return seen[0]


def empty(*shape): return Tensor.empty(*shape)


CASES = {
    # tinygrad's test_memory_planner.py
    "simple": lambda: synthetic([[0, 1, 2], [1, 2, 3], [4, 3], [5, 2]]),
    "some_held": lambda: synthetic([[0, 1, 2], [1, 2, 3], [4, 3], [5, 2]], held=(0, 2)),
    "all_held": lambda: synthetic([[0, 1], [1, 2], [4, 3]], held=(0, 1, 2, 3, 4)),
    "reused": lambda: synthetic([[0, 1, 2], [1, 2, 3], [4, 3], [5, 3], [6, 5, 0], [7, 8], [8, 9], [9, 3, 5],
                                 [11, 0], [11, 10, 5], [12, 11, 0], [6, 12, 7], [13, 6, 11]], held=(0, 8)),
    "very_small": lambda: synthetic([[0, 1], [3, 4]], held=(0,), sizes={1: 32, 3: 4, 4: 6}),
    "big": lambda: synthetic([[0, 1], [3, 4]], held=(0,), sizes={1: 1 << 40, 3: 1 << 30, 4: 1 << 50}),
    "copy_apart_from_compute": lambda: synthetic([[0, 1], [1, 2], [3, 2]], copies={(1, 0)}),
    "copies_share": lambda: synthetic([[0, 1], [2, 1], [3, 2]], copies={(1, 0), (2, 1)}),
    "computes_share": lambda: synthetic([[0, 1], [2, 1], [3, 2], [4, 3]], copies={(1, 0)}),
    "copies_held_mixed": lambda: synthetic([[0, 1, 2], [1, 3, 2], [4, 3], [5, 4, 0]], copies={(1, 0), (3, 1)}, held=(0,)),
    "copy_chain": chain,
    "sizes": lambda: synthetic([[0, 1, 2], [3, 1], [4, 3, 2], [5, 4], [6, 5, 1]],
                               sizes={0: 1000, 1: 70000, 2: 33, 3: 4096, 4: 257, 5: 9, 6: 1 << 20}),
    "disk": lambda: synthetic([[0, 1], [2, 1]], device="DISK:/tmp/tolk"),
    **{f"random_{k}": (lambda k=k: randomly(k)) for k in range(12)},
    # real schedules
    "softmax": lambda: planned(lambda: empty(64, 64).softmax(-1)),
    "attention": lambda: planned(lambda: empty(2, 2, 8, 4).scaled_dot_product_attention(empty(2, 2, 8, 4), empty(2, 2, 8, 4))),
    "matmul_chain": lambda: planned(lambda: ((empty(32, 32) @ empty(32, 32)).relu().contiguous() @ empty(32, 32)).exp()
                                    .contiguous().sum(0)),
    "convs": lambda: planned(lambda: empty(1, 2, 8, 8).conv2d(empty(4, 2, 3, 3)).relu().conv2d(empty(4, 4, 3, 3)).sum()),
    "copies": lambda: planned(lambda: (empty(64, 64).to("CPU:1").exp() + 1).to("CPU:2").sum()),
    "sort": lambda: planned(lambda: empty(64).sort()[0]),
}

DEBUG = ["simple", "sizes", "copies"]


def declare(name, case):
    def given(): return case()
    def made(): return memory_plan_rewrite(case())
    given.__name__, made.__name__ = name, f"{name}_planned"
    graph(given)
    graph(made)


def declare_debug(name, case):
    def printed():
        linear, out = case(), io.StringIO()
        with Context(DEBUG=1), contextlib.redirect_stdout(out): memory_plan_rewrite(linear)
        return out.getvalue().rstrip("\n")
    printed.__name__ = f"{name}_debug"
    text(printed)


for name, case in CASES.items():
    declare(name, case)
for name in DEBUG:
    declare_debug(name, CASES[name])
