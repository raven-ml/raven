# tolk

tolk is tinygrad's compiler, ported to OCaml at the commit `TINYGRAD` in
`test/gen/generate.py` pins. It is two libraries. `tolk`
is a compiler: it depends on no runtime, takes a sink and a target, and
returns data. That data is source, binaries and memory plans, and the
schedules of calls that run them. `tolk.engine` runs that data on rig, which
owns every driver. rune lowers nx programs to tolk and drives the engine.

## Layout

The library `tolk` (module `Tolk`) has one module per tinygrad file.
Each file sits at its tinygrad path, and `lib/dune` uses
`(include_subdirs unqualified)`, so module names are flat: `uop/ops.py` is
`lib/uop/ops.ml`, the module `Tolk.Ops`. Whoever knows a file in one tree
finds it in the other by its path.

The namespace is flat because dependencies must be per file, as Python's
imports are. With directories as modules (`qualified`), naming `Codegen.X`
depends on every module under `codegen/`, and tinygrad's directories import
each other both ways: `uop/symbolic.py` uses
`codegen/decomp/transcendental.py`, which uses `uop/ops.py`, and dune reports
a dependency cycle between them although the files form none.

A module is named after its file, with two rules:

- **A package `__init__.py`** lives in the file named after its directory:
  `codegen/__init__.py` is `lib/codegen/codegen.ml`, `Codegen`. The exception
  is `uop/__init__.py`, which is `lib/uop/op.ml`, `Op`, since `Ops` is
  `uop/ops.py`; `Op.t` is one operation.
- **A file below the top whose name is taken**, by another in-scope file or
  by a Stdlib module, takes its directory's name as a prefix:
  `codegen/decomp/dtype.py` is `lib/codegen/decomp/decomp_dtype.ml`,
  `Decomp_dtype`, since `dtype.py` is `Dtype`. Without the prefix a module
  would hide the other one from the whole library. Of two such files, the one
  tolk keeps only part of takes the prefix.

The modules not named after their file:

| tinygrad | tolk file | module |
|---|---|---|
| `uop/__init__.py` (the `Ops` enum, `GroupOp`) | `lib/uop/op.ml` | `Op` |
| `uop/weak.py` | `lib/uop/uop_weak.ml` | `Uop_weak` (Stdlib has `Weak`) |
| `uop/ops.py`: the `UOp` methods that need `simplify` (shapes, movement, resolving, divisibility, evaluating symbolic integers) and those that read shapes (storage, variables, calls and programs); the rules `simplify` rewrites with: `uop/symbolic.py`'s `symbolic_simple`, `commutative` and `symbolic`, `uop/divandmod.py`, `uop/movement.py` and `uop/weak.py`'s `pm_uncast_const` | `lib/uop/shape.ml` | `Shape`, above `Ops`: a symbolic size is compared by simplifying it, and the rules read shapes (DIVERGENCES D4) |
| `codegen/__init__.py` | `lib/codegen/codegen.ml` | `Codegen` |
| `codegen/decomp/dtype.py` | `lib/codegen/decomp/decomp_dtype.ml` | `Decomp_dtype` (`dtype.py`) |
| `codegen/decomp/op.py` | `lib/codegen/decomp/decomp_op.ml` | `Decomp_op` (`uop/__init__.py`'s `Op`) |
| `renderer/cstyle.py`'s `create_non_native_float_pats`, `cast_float_to_bf16` and `pm_manual_bf16_cast` | `lib/codegen/decomp/decomp_dtype.ml` | `Decomp_dtype`: rules of types, which the instruction sets take too |
| `uop/ops.py`'s pickling of graphs (`UOp.__reduce__`), which tinygrad's disk cache stores | `lib/uop/graph.ml` | `Graph`: graphs as text, the format of the goldens, since OCaml has no pickle |
| `codegen/opt/__init__.py` | `lib/codegen/opt/opt.ml` | `Opt` |
| `renderer/__init__.py` | `lib/renderer/renderer.ml` | `Renderer` |
| `renderer/__init__.py`'s `Renderer.asm`, and what `renderer/x86.py` has for every machine: `ISARenderer`, `LinearContext`, the functions on registers, `alloc_vregs` and the rules of `pre_isel_matcher` | `lib/renderer/isa.ml` | `Isa`, what a renderer outputs (`Renderer.t.output`) |
| `renderer/x86.py`, the rest | `lib/renderer/x86.ml` | `X86`; what of it holds for other instruction sets is in `Selection` and `Lines` |
| `codegen/__init__.py`'s schedule linearizer, `create_schedule` to `create_linear` | `lib/codegen/schedule.ml` | `Schedule`: it orders a graph's kernels into calls, where `Codegen` compiles one kernel to a program, and neither uses the other |
| `tensor.py`'s `pm_export` with `to_extern`, `canonicalize_alloc` and `export_call`, and the binding of its externs, `link_linear`'s in `engine/realize.py` | `lib/codegen/schedule.ml` | `Schedule`'s `export`, `bind_externs` and `bindings`: the caller gives tolk a graph over its buffers, as `Tensor.realize` gives it to `Tensor.export` |
| `runtime/ops_metal.py`, its `MetalCompiler` | `lib/runtime/support/compiler_metal.ml` | `Compiler_metal` (DIVERGENCES D4) |

The mixins have no files: the methods `UOp` keeps from `mixin/*.py` are
folded into `Ops`, and those that read shapes into `Shape`. No other in-scope file shares its name with
another or with a Stdlib module. An empty `__init__.py` has no module.

What tolk adds to a file and forms one concept is a module beside it, so that
the file's own module reads as the file does. Those of code generation, under
`lib/codegen/`:

| module | what it holds |
|---|---|
| `Mapped` | values stored with their readers' maps applied |
| `Loops` | values that share a loop, and values kept out of one |
| `Rows` | rows reduced where they are read |
| `Fusion` | which stages are stored, and which are computed where they are read |
| `Launches` | the calls of a schedule that run as one |
| `Heuristic_common`, `Heuristic_host` | `Heuristic`'s rules for every target and for the host |
| `Stage` | tensor cores' operands staged through shared memory, and a host's decoded panels |
| `Uniform_gates` | reduces that run only where a uniform gate holds |
| `Uniform` | values the same for every thread of a workgroup |
| `Branches` | branches around the work of gated stores |
| `Chains` | a float sum's terms in blocks |
| `Mulacc` | multiply-adds: those of sums of products, and narrow ones rounded once |
| `Exact` | division and square roots from a processor's seeds, rounded once |
| `Unrolled` | a reduce's unrolled lanes, combined into its running value |
| `Lanes` | the lanes of a value, by position |
| `Vectors` | operations and transposes computed on vectors of lanes |
| `Blocks` | a host program's loop in blocks |
| `Launcher` | a launch as the program of its members' bodies |
| `Settle` | what each instruction of a listing waits for, from a table of times |
| `Lowered` | lowered kernels, kept for their next lowering |
| `Compiled_text` | the text compiled for a program, without what shows its kernel |
| `Program_key` | a program's key, in memory and on disk |
| `Shared_compiles` | a text several workers render, compiled once |

And under `lib/renderer/`, where tinygrad selects a processor's instructions for
x86-64 alone. The others are tolk's own, for hosts and for GPUs without their
vendor's compiler, and their interfaces say what they do:

| module | what it holds |
|---|---|
| `Listing` | machine instructions as data, and the lists of them that make a kernel |
| `Selection` | what selecting a kernel's instructions asks of its nodes, whatever the instruction set |
| `Lines` | the lists of instructions of a set of rows, around allocation and to a listing |
| `Host` | what the instruction sets of host processors share: a function's arguments and calls, and a renderer's limits |
| `Gpu` | what the instruction sets of GPUs share: a kernel's arguments, its threads' places, and the estimates its quotients are made from |
| `Cuda_plan` | how kernels are planned for NVIDIA's GPUs, whichever renderer writes their code |
| `Arm64` | arm64's instructions, their encoding and the renderer that selects them |
| `Riscv64` | riscv64's instructions, their encoding and the renderer that selects them |
| `Word` | instructions that are fields of one word, written and read back |
| `Nvidia` | NVIDIA's instructions, their encoding, the waits between them and the renderer that selects them |
| `Amd` | AMD's instructions, their encoding, the waits between them and the renderer that selects them |

## Exclusions

What tolk does not port from tinygrad, and why. Keeping part of a file
is scope, not a divergence: the part left out is listed here, and
`DIVERGENCES.md` lists only what tolk does differently.

| Not ported | Reason |
|---|---|
| `tensor.py` but `pm_export`, `function.py`, `nn/*`, and the `Tensor` surface of `mixin/*`: dtype shorthands, creation, reductions, randomness, the composite ops of `mixin/op.py` | nx and kaun are raven's frontend, and tinygrad's decompositions there are rune's lowering. The mixin methods `UOp` itself uses stay in the IR. |
| `TinyJit`, `_TinyJit` and `_prepare_jit_inputs` in `engine/jit.py` | the `Tensor` surface of the jit; rune walks the parameters with `Ptree`. |
| The device registry of `device.py`, which finds a device by its name | the engine has no registry: the trace hands `link` the device of each buffer (RFC 0012). |
| `device.py` but `Compiled`'s choice of renderer: `ALL_DEVICES`, `MultiBuffer`, `BufferStorage`, the allocators, `Program`, the rest of `Compiled` (its timeline, runtime buffers, signal waits, synchronization, interfaces and `link_bufs`) and `enumerate_devices_str`; the renderers that `Compiled` lists but tolk does not port (LLVM, LVP, PTX, NVCC, NAK, HIPCC) | the runtime is `tolk.engine`'s and rig's (see D3), and those renderers are excluded above. |
| `TinyELF` in `renderer/__init__.py` but `iter_sig`: the record and `from_program` | the engine reads a program's binary and name from the program; nothing read a program's profile key. |
| In `select_renderer` of `device.py`, the choice among several renderers: trying each in order until one is made (`select_first_inited` in `helpers.py`), and the misspelling that `select_by_name` in `helpers.py` suggests (`difflib.get_close_matches`), with `select_by_name` itself | each device has one renderer by default: a target that names one tolk does not port fails with `D has no renderer 'R'`, and one that names none gets the device's first, or on a host the one `MACHINE_CODE` chooses, `X86` on x86-64 where it is unset. |
| Pickling a captured jit (`CapturedJit.__reduce__`) | raven has no persistent jit cache. |
| `mixin/gradient.py` and the `compute_gradient` path | rune owns differentiation. |
| `llm/*` | models are examples or a package of their own, never part of the compiler. |
| `viz/*` and the viz hooks in `helpers.py` | a Python web UI. |
| `tqdm`, `fetch` and `fetch_fw` in `helpers.py` | progress bars and downloads belong to the programs and packages that need them. |
| The profile events of `helpers.py` and `device.py` | rig's `Profile` records them. |
| The runtime: drivers, allocators, `Program`, memory, ELF loading, each `runtime/ops_*.py` but `MetalCompiler`, with the AMD and NV definitions in `runtime/autogen/*` that `ops_amd.py` and `ops_nv.py` encode, and `runtime/support/elf.py` | rig owns it, and `tolk.engine` drives it (see D3, D146). |
| `runtime/support/memory.py`: `TLSFAllocator`, `MMIOInterface`, `BumpAllocator`, `AddrSpace`, `VirtMapping`, `PageTableTraverseContext`, `MemoryManager` | they map and allocate device memory, which is rig's (see D3); the memory planner places its buffers without an allocator (D477). |
| `renderer/{ptx,llvmir,nir,wgsl}.py` | no raven target renders with them by default. |
| `pm_validate_wmma_rdna3`, `pm_validate_wmma_rdna4` and `pm_validate_wmma_cdna` in `renderer/tc.py` | only `renderer/llvmir.py`, excluded above, applies them. |
| A node as the shift count of `shl` and `shr` in `codegen/decomp/transcendental.py` | every caller shifts by a number. |
| `renderer/amd/*` | `Amd` writes RDNA4's instructions from tables of its own, for a target that names it; comgr compiles the others. |
| The OpenCL, Intel, QCOM, WGSL and TCC languages of `renderer/cstyle.py`; the NVCC, HIPCC, PTX, TCC and X86 compilers; `compiler_{llvm,mesa,qcom}.py`; the refusal of `codegen/memory.py`'s `_can_plan` to plan buffers on `CL` and `WEBGPU` devices, which cannot view a buffer; the refusal of `UOp.contiguous_view` (`uop/ops.py`) to find a view on them; and `buffer_limit` in `codegen/rangeify.py` with its setting `MAX_KERNEL_BUFFERS`, as only WebGPU limits the buffers of a kernel, to 8 | not raven targets, or they need a full toolchain. |
| `runtime/support/compileserver.py`, with `Compiler.server` and `Compiler.compile_server` in `renderer/__init__.py`, which start it and talk to it | compilation workers are domains (see D5). |
| `runtime/support/c.py` but `DLL.findlib`, and in `findlib` the macOS shortcut for `libc` and `m`, since no caller loads either: the ctypes structures, pointers and bindings, and `runtime/autogen/*` | raven has no ctypes: the compilers' worker programs declare the few NVRTC and comgr functions they call, and load the library that `C.findlib` finds. The second name under which tinygrad loads comgr 3 (`comgr_3`, with its override `COMGR_3_PATH`) is scope: both names search the same paths, and `lib<p>.so[.0-9]*` finds ROCm 6's `libamd_comgr.so.2` and ROCm 7's `libamd_comgr.so.3` alike (ROCm 7's name is from its release layout, unverified on an install), so tolk loads one library, found by `findlib`, and picks the constants of its version. |
| In `runtime/ops_metal.py`'s `MetalCompiler`: the import of the LLVM library before MTLCompiler, which only keeps tinygrad's own LLVM from sharing MTLCompiler's symbols, `__reduce__`, and `disassemble`, which runs a checkout of the applegpu disassembler under tinygrad's `extra/` | tolk loads no LLVM, has no pickling, and has no `extra/`. Each worker process makes one code generation service, which serves every compiler (D5), where tinygrad makes one per compiler. The rest of `ops_metal.py` is rig's (D146). |
| In `runtime/ops_amd.py`: `ProfileSQTTEvent`, `PMCSample` and `ProfilePMCEvent`, and the settings `SQTT_ITRACE_SE_MASK`, `SQTT_LIMIT_SE`, `SQTT_SIMD_SEL`, `SQTT_TOKEN_EXCLUDE`, `SQTT_BUFFER_SIZE` and `PROF_SLOTS` | a run's counters and thread traces are words tolk encodes for rig's AMD driver, which it does not yet; the rest of `ops_amd.py` is rig's (D146). |
| `pretty_ptx` in `runtime/support/compiler_cuda.py` | it colours PTX for the `DEBUG>=5` print of `runtime/ops_cuda.py`, which loads programs and is rig's (see D146). |
| `jitlink_check` and `osx_docker_cmd` in `runtime/support/compiler_cuda.py`, with the macOS branches of `NVRTCCompiler` | they serve the PTX compiler and the compile server, both excluded above. |
| The `cachekey` argument of `ClangCompiler` in `runtime/support/compiler_cpu.py` | only `TCCCompiler`, excluded above, passes it. |
| `ImageDType` and image paths | only OpenCL and QCOM use them. |
| The `IMAGE` branch of `gated_given_valid` in `uop/symbolic.py` | an image path, excluded above. |
| `_drop_valid_stmts`, `simplify_valid_image_load`, `image_valid_dims`, `transform_to_image`, `store_image` and `pm_simplify_add_image` in `codegen/late/coalesce.py`, and the image lengths of its `memory_coalescing` | image paths, excluded above. |
| The DSP renderer of `runtime/ops_dsp.py`, the DSP lengths of `memory_coalescing` in `codegen/late/coalesce.py`, the DSP upcast limit of `Scheduler.apply_opt` in `codegen/opt/postrange.py` and the DSP upcasts of `hand_coded_optimizations` in `codegen/opt/heuristic.py` | Qualcomm's Hexagon DSP is not a raven target. |
| The QCOM grouping limit and workgroup sizes of `hand_coded_optimizations` in `codegen/opt/heuristic.py`; the order of its QCOM local splits, innermost axis first, is every GPU's outside a blocked contraction (D486) | QCOM's OpenCL renderer is excluded above. |
| The `IMAGE` branches of `hand_coded_optimizations` in `codegen/opt/heuristic.py` | image paths, excluded above. |
| `BEAM_DEV_TIMEOUT` in `codegen/opt/search.py`, the time limit a measurement passes to `time_call`, with the infinite time of a measurement that exceeds it | the search times candidates with the timing it is given, which runs them, so a limit on a run is the timing's (see D3). `BEAM_TIMEOUT_SEC`, the compilation's limit, is D124. |
| `sum_acc_dtype` in `dtype.py`, with the `SUM_DTYPE` it reads | its readers are the `Tensor` surface of `mixin/*`, excluded above: rune's lowering picks the accumulator of a sum. |
| The numpy and torch interop of `dtype.py` (`_to_np_dtype`, `_from_np_dtype`, `_to_torch_dtype`, `_from_torch_dtype`) | raven's arrays are nx's, and rune maps nx's types onto `Dtype`. |
| `dtypes.int8s`, `int16s`, `int32s` and `int64s` in `dtype.py` | only tinygrad's x86 renderer reads them. |
| `uop/validate.py`, whole: every function in it builds z3 terms, and its one entry point, `validate_index_with_z3`, is the optional z3 check of `uop/spec.py` | raven has no SMT solver among its dependencies. With `CHECK_OOB`, an access whose index bounds do not prove it in range fails the check, and says that the bound could not be proven without a solver. |
| `_render_with_splits` and `renderer_infer` in `uop/render.py`, with the `pm` argument of `UOp.render`; the Python source of `uop/upat.py`, and the setting `UPAT_COMPILE` | they generate Python source: `renderer_infer` writes the expressions that `UOp._sym_fxn` executes, and is the only other matcher `UOp.render` takes. tolk compiles each pattern to closures, as `upat_compile` does to source, and has no interpreted path for `UPAT_COMPILE` to select. |
| `parse_uir` in `uop/uir.py`, with what only it reads (`_tokens`, `_ops`, `_dtypes`, `_named_parse`, `_lit`, `_eval`, `_tuple_keys`, `_build`); and the Unicode word characters that `_val` writes bare | `parse_uir` evaluates the Python objects the text names, and tolk reads no such text: `Uir` writes a listing for diagnostics. Names are ASCII in practice, and Unicode's character classes need tables with no consumer. |
| `GroupOp.UnaryElementwise`, `ShapeChanging`, `PassthroughDType` and `PromoteDType` in `uop/__init__.py` | they let `dtype_from_uop` and `UOp._shape` in `uop/ops.py` find an operation's rule by a set lookup before their match, a speedup of the interpreter; `Ops.dtype_of` and `Shape` match each operation. |
| The code generation of `UOp._sym_fxn` in `uop/ops.py` | it generates Python source; `sym_infer` evaluates the expression directly, with the same arithmetic. |
| Match tracking in `uop/ops.py`: `TRACK_MATCH_STATS`, `PRINT_MATCH_STATS`, `match_stats`, `TrackedPatternMatcher`, `rewrite_group`, `TrackedGraphRewrite`, `RewriteTrace`, `UOp.trace_num`, `uop_fields`, `launch_viz`, process-replay capture with `PROCESS_REPLAY_LOC` and `get_process_replay_loc`, `get_location`, `UPat.location`, and the `name` of `graph_rewrite` and `substitute` | they serve viz and profiling; without them `rewrite_group` only calls its function, so passes are called directly. |
| Pickling in `uop/ops.py` and `renderer/__init__.py`: `Renderer.__reduce__`, `UOp.__reduce__`, `CallInfo.__reduce__`, `UPat.__reduce__`, `PatternMatcher.__reduce__`, `deconstruct_function`, `TEST_PICKLE` | raven has no persistent jit cache. |
| `CallInfo.grad_fxn`, `CallInfo.precompile_backward`, and the `grad_fxn` of `UOp.call` | rune owns differentiation. |
| The `name` of `UOp.alloc` in `uop/ops.py` | only runtimes name an allocation (`runtime/ops_qcom.py`, `runtime/ops_rdma.py`, `runtime/support/usb.py`), and the runtime is rig's (D146). |
| `uopfunc` and `pm_renumber_slots` in `uop/ops.py` | a decorator that traces a Python function into a call body, its arguments made parameters, and renumbers the body's ranges and registers; a front end builds a body's parameters itself. |
| `UOp.__getitem__` | Python's subscript syntax; its buffer path is `shrink`, `permute` and `index`, which callers compose. |
| The parts of `uop/ops.py` whose readers are not ported or have a form of their own: `UOp.set`, `contract`, `clone`, `empty_like`, `unbind_all`, `launch_dims`, `store_call`, `call_with_output`, `call_with_outputs`, `needs_storage`, `unbound_outputs`, `has_unbound_outputs`, `UOp.__float__`, `srender`, `UPat.or_after`, `UPat.backedge`, `pm_drop_after`, `gate_kernel_sink` and the `bind_on_realize` of `ParamArg` | no tolk module uses them: `tensor.py`, `function.py`, `mixin/*`, viz and the runtime that read them are excluded, and `Codegen` asks `Kernel` arguments where `gate_kernel_sink` stops a walk. |
| `__add__` and `simplify` of `Estimates` in `renderer/__init__.py` | the queue encoding sums estimates, and is excluded below; `Estimates.of_uops` counts a program's. |
| `frag_coords` of `TensorCore` in `renderer/tc.py` | `runtime/ops_python.py` reads it, whose place the tests' reference interpreter takes; the suites' `Fragments.coords` holds it to tinygrad's. |
| `UOp.on_creation_device` | its readers, the `NPY` and `PYTHON` devices, are not ported. |
| `Ops.PYLITERAL` and `Ops.REWRITE_ERROR` in `uop/__init__.py`, with the code that handles them (`dtype_from_uop` and `UOp._shape` in `uop/ops.py`, the spec tables in `uop/spec.py`) | produced only by the pattern compiler's code generation and viz, both excluded. `Tolk.Op › t › lacks only the golden's operations the README leaves out` pins it. |
| The multi-device rewrite: `codegen/multi.py` and `codegen/allreduce.py`; `Ops.MSELECT`, `Ops.MSTACK`, `Ops.UNSHARD` and `Ops.ALLREDUCE` (`uop/__init__.py`), with their constructors, devices and shapes in `uop/ops.py`, their rules in `uop/spec.py` and their handling in `codegen/{__init__,indexing,memory,prepare,rangeify}.py` and `engine/realize.py`; a tuple of devices as a placement, with the device range it carries; `AxisType.DEVICE`, with the `_device_num` variable a call lifts it to (`uop/ops.py` `UOp.lift_args` and `UOp.variables`, `codegen/rangeify.py` `add_arg`); the in-kernel shards that `full_rewrite_to_sink` resolves with the same rewrite (`codegen/__init__.py`); the settings `RING`, `ALL2ALL`, `ALLREDUCE_CAST`, `NODE_NDEVS`, `LATE_ALLREDUCE` and `RING_ALLREDUCE_THRESHOLD` | no consumer. nx's eager engine runs its own per-operation partition of a value placed over several devices; rune's jit declines such a program today, and its sharded jit lowers nx's partition into one-device kernels and copies, so that one layer states each fact of a partition, where the rewrite would state it again and reshard differently sharded sources without saying so. A program is compiled for one device. In-kernel shards serve hand-written kernels, which raven does not build. If multi-GPU scale needs an allreduce algorithm (ring, hierarchical), it belongs in nx's partition, with `codegen/allreduce.py` as its reference. `Tolk.Op › t › lacks only the golden's operations the README leaves out` pins the operations. |
| RDMA splitting (`split_rdma` in `codegen/hcq2.py`), and its encoding in `runtime/ops_rdma.py` | multi-node placement is not designed yet. |
| `engine/realize.py`: running a schedule (`get_call_kernels`, `track_stats`, `first_run_cache`, `get_runtime`, `runtime_cache`, `capturing`, `ExecContext`, `_resolve`, `_buffer`, `exec_copy`, `exec_kernel`, `exec_validate`, `exec_hcq`, `pm_exec`, `run_linear` and `time_call`) and linking it (`devices_of`, `LinkCtx`, `bufferize_buf`, `resolve_extern`, `resolve_getaddr`, `_write_host`, `fold_words`, `resolve_after`, `pm_resolve_link` and `link_linear`) | running a schedule is `tolk.engine`'s (see D3), which turns the compiled calls into a program of rig's (D146). |
| Validation against the CPU: `VALIDATE_WITH_CPU`, `_validate`, `pm_validate`, `exec_validate`, and `compile_linear`'s `validate` | a debugging aid that runs each kernel again on the CPU; rune's tests compare compiled values with nx.cpu. |
| `codegen/hcq2.py` but its call readers (`get_call_arg_uops`, `get_call_kernel_args` and `estimate_uop`, which are `Hcq2`'s) and `layout_args`: the record of a call that submits queues (`HCQInfo`), the queues' commands, fences and patches, the unwrapping of multi-device calls (`pm_unwrap_multi`), staging copies (`pm_insert_copy_staging`), batches (`sched_batches`), the queue encoding (`QueueRenderer`, `assemble`) and the lowering of calls to queues (`pm_lift`, `pm_lower_call`); and `hcq_compile` in `codegen/compile.py`, which runs them; and `get_call_outs_ins` and `get_call_name`, which the queues' fences and the report of a call read | rig encodes the queues, orders the work and stages copies, and `tolk.engine` turns the compiled calls into a program of rig's, with its own `layout_args` (D146). |
| `Compiled.pm_lower` and `Compiled.pm_link` of `device.py`, and the queue renderers, `QueueRenderer` of `codegen/hcq2.py` and its subclasses | tolk encodes no queue (D146). |
| Peer groups of interfaces (`peer_group` in `device.py`, from PCI, USB and remote interfaces) | interfaces are rig's. |
| The command-queue vocabulary of the IR: `UOp.getaddr` (`uop/ops.py`), `spec_hcq` in `uop/spec.py` and in `spec_full`, `CallInfo.hcq` and the `hcq` of `UOp.call` (`uop/ops.py`), and the `HCQInfo` branch of `estimate_uop` in `codegen/hcq2.py` | only the queue encoding, excluded above, makes them: tolk encodes no queue (D146). `Ops.GETADDR` stays an operation, with its type and shape. tinygrad's goldens carry `spec_hcq`; tolk's verdicts without it are `uop/spec/verdicts.tolk`. |
| MOCK interfaces and the PYTHON device | raven has no mock drivers; `runtime/ops_python.py` survives only as the tests' reference interpreter. |
| PMA profiling; `NVEncDecRenderer`; USB | no consumer. |
| In `renderer/cstyle.py`: the barrier of `Ops.BARRIER`'s arg `"system"` (each language's `barrier` table), and the call of a `NATIVE` that names no symbol (`NativeInfo(None)`), through the address its call's first argument holds | only the queue encoding, the NVMe, RDMA and USB kernels of the runtime, and `extra/remote/serve2.py` make them, all excluded above or outside `tinygrad/`. |
| The parts of `helpers.py` that serve Python: `argfix`, `get_shape`, `fully_flatten`, `is_numpy_ndarray`, `make_tuple`, `to_tuple`, `get_child`, `fromimport`, `panic`, `suppress_finalizing`, `disable_gc`, the ctypes helpers (`from_mv`, `to_mv`, `mv_address`, `to_char_p_p`), code pickling, `Profiling`, and `lines`, `printable` and `get_stacktrace` | they work around Python's typing, interpreter, GC or FFI; OCaml types state shapes and arities, and raven has no ctypes. |
| The parts of `helpers.py` OCaml's standard library provides: `flatten`, `partition`, `unwrap`, `merge_dicts`, `count` | `List.concat`, `List.partition`, `Option.get`, `Map.union` and a counter reference. |
| The parts of `helpers.py` whose readers are not ported: `is_image_shape`; `strides_for_shape` and `all_int` on symbolic integers (they live with the symbolic integer type in `Ops`); `polyN` of anything but a node (of a node it is `Transcendental.poly_n`, beside its one reader, since `Helpers` precedes `Ops`); `round_down`, `next_power2`, `floordiv`, `floormod`, `lo32`, `hi32`, `data64`, `data64_le`, `to_be32`, `to_be64`, `getbits`, `i2u`, `get_single_element`, `pluralize`, `size_to_str`, `diskcache_clear`, `word_wrap`, `pad_bytes`, `colorize_float`, `temp`, `stderr_log`, `Timing`, `BASEDIR`, the `diskcache` decorator; `capstone_flatdump` and `wait_cond`; `to_name`; `ceildiv` of a float or a node; `flat_to_grouped` and `resolve_pool_pads`; `Target.parse`, a front end's, and `Target.opts` and `Target.get`, which read the device properties for the runtime, the command queues (`codegen/hcq2.py` and the `hcq` renderer of `Device.renderer_for`) and viz | no tolk module uses them: the frontend, viz, pickling, the command queues and the runtime that read them are excluded above. |
| `cdiv` and `cmod` in `helpers.py` | their readers, `exec_alu` and the bounds of `uop/ops.py`, compute on `Dtype.value`, which `Ops` divides itself. |
| CPython's leniency in `int()` and `float()`, which tinygrad's `getenv` inherits, and so do the readers of an architecture's integer through `int()` (`get_cuda` of `renderer/tc.py`, the CUDA and Metal renderers of `renderer/cstyle.py`): Unicode white space and decimal digits, and integers beyond OCaml's `int`; and `int()`'s refusal of a decimal of more than 4300 digits | environment values and architecture names are ASCII in practice, matching it needs Unicode tables with no consumer, and no setting or architecture needs integers beyond `int` or written with thousands of digits. |
| CPython's refusal to convert an integer whose magnitude rounds to 2^1024 or more (at least 2^1024 - 2^970) to a float (`float(x)` raises `OverflowError`), which `dtype.py`'s `const`, `truncate` and `bitcast` inherit, and so does bounds arithmetic mixing such an integer with a float | an accident of the host language: IEEE conversion rounds such an integer to the infinity of its sign in a double, and once, as the finite value it is, in a narrower float: to the infinity of its sign in a 16-bit or 32-bit float, and to the greatest finite value of its sign in an 8-bit float. |
| CPython's `TypeError` when `exec_alu`'s WHERE picks an `Invalid` branch, and `Invalid`'s truth as a condition | an accident of the host language: the chosen branch is the result, `Invalid` included, and an `Invalid` condition is refused. |
| The integer `0` that `helpers.py`'s `cdiv` and `floordiv` return on a zero divisor, whatever the operands, which `exec_alu` keeps for the weak float type | an accident of the host language: a float division by zero gives a float zero. |
| CPython's treatment of constants other than integers in `codegen/decomp/op.py`: its power-of-two rules find `True` and `2.0` among the integer keys of `powers_of_two`, `fast_idiv` divides by `True` as by `1` and by a float until `d & -d` raises `TypeError`, and `fast_idiv` and the `c1 < x & x < c2` rule raise `TypeError` on `Invalid` | an accident of the host language: these rules decline a constant that is not an integer. `Tolk.Decomp_op › late_patterns › fast_idiv's rule declines a divisor that is no integer` pins it. |
| CPython's failures in `codegen/gpudims.py` when `_split_dims` must split a symbolic size (`bool` or `math.sqrt` of a node) or a size that rounds to no finite float (`OverflowError` of `math.sqrt`), or has fewer than three bounds (`IndexError`) | an accident of the host language: each raises the `Invalid_argument` "cannot limit dim" that sizes which cannot fit raise. `Tolk.Gpudims › grouped_dims › lays out each launch as its golden states › grouped_dims.golden` and `Tolk.Gpudims › grouped_dims › refuses a symbolic size it must split › grouped_symbolic_failures.golden` pin it. |
| `group_gpudims` in `codegen/gpudims.py` putting a warp's size, a node if symbolic, among the integers of `local_max` | an accident of the host language: bounds are integers, so a warp's bound is its size's upper bound, as `_group_dims` bounds a symbolic size. `Tolk.Gpudims › group_gpudims › keeps a symbolic warp on its own axis › group_gpudims_symbolic_warp.golden` pins it. |
| CPython's `ValueError` when `UOp._min_max` in `uop/ops.py` shifts the bounds of a shift by a constant negative count, when `exec_alu` computes such a shift, and when `uop/symbolic.py` folds one or computes `1 << k` for a mask | an accident of the host language: a shift by a negative count is undefined, so its bounds are its type's, `exec_alu` refuses it with `Invalid_argument`, and folding such a shift declines. `Tolk.Ops › vmin and vmax › of a shift by a negative constant are its type's`, `Tolk.Ops › exec_alu › raises for a shift by a negative count, which has no value` and `Tolk.Shape › symbolic_simple › constants › an operation on constants of one type is its value, and stays where it has none` pin it. |
| CPython's arithmetic on a constant other than an integer in `mark_range_mod` of `codegen/simplify.py`, which asks whether a range's size divides a `True` or a float remainder | an accident of the host language: the rule declines a constant that is not an integer. `Tolk.Simplify › pm_split_ranges › a remainder by a constant that is not an integer leaves the range` pins it. |
| `exec_alu`'s missing rule for `FDIV` in `uop/ops.py` (a `KeyError`), and CPython's `ZeroDivisionError` for a float division by zero | an accident of the host language: `exec_alu` divides floats as IEEE does, as D416 states. `Tolk.Ops › exec_alu › exec_alu_values.golden` (op=Ops.FDIV) pins it. |
| CPython's `OverflowError` for a float power that overflows, which `uop/ops.py`'s `safe_pow` lets through `exec_alu` | an accident of the host language: `exec_alu` gives the infinity IEEE gives, as `safe_exp2` already does for `exp2`. |
| CPython's `CalledProcessError` from `ClangCompiler.compile` in `runtime/support/compiler_cpu.py`, which leaves Clang's diagnostics on the terminal where the other compilers raise `CompileError`; and the comgr log that `compile_hip` in `runtime/support/compiler_amd.py` prints on standard output before raising `compile failed` | an accident of the host language: `subprocess` raises its own exception, and printing is how a Python script reports. A toolchain's rejection is a `Compile_error` that carries its message: Clang's diagnostics, NVRTC's log, comgr's log. |
| The order in which `pathlib.iterdir()` lists a directory, which decides the library that `DLL.findlib` in `runtime/support/c.py` finds when several files there match `lib<p>.so[.0-9]*` | an accident of the host language: the file system chooses that order. `C.findlib` takes the first match in the order of names. `Tolk.C › findlib › the first ELF file in the order of names is found` pins it. |
| CPython's `struct` packing every float16 NaN as the canonical `0x7e00`, of its sign, and its conversions between float32 and double quieting a signalling NaN, which `dtype.py`'s `float_to_fp16`, storage conversions and `bitcast` inherit | an accident of the host language: storage and `bitcast` keep a 16-bit or wider NaN's bits, as a kernel's bitcast and nx's do, and a conversion quiets a signalling NaN and keeps its payload, which the NaN rule of `DIVERGENCES.md` allows. |
| CPython's iteration order of a set of integers, which orders the candidate divisors of `nest_by_factor` in `uop/divandmod.py`, and so decides which of two equally small results it keeps | an accident of the host language: `Shape.div_and_mod_symbolic` tries the divisors in increasing order. `Tolk.Shape › div_and_mod_symbolic › rewrites each recorded division as its golden states › divandmod/test_div_by_factor_tie_break.golden` pins it. |
| CPython's `TypeError` when a rule of `uop/symbolic.py` or `uop/divandmod.py` orders or computes with the value of `Invalid`, which is no number, its `OverflowError` or `ValueError` when `simplify_pow` takes the integer part of an infinite or NaN exponent, and when a cast of an infinite or NaN constant to an integer type folds | an accident of the host language: such a rule does not apply. The power is left for `sym` to compute with `xpow`, and the cast stays, since the conversion has no value. `Tolk.Shape` pins each: `values of constants › a rule that computes with the value of invalid does not apply` and `div_and_mod_symbolic › a rule that computes with the value of invalid does not apply`, `symbolic_simple › powers › x ** infinity and x ** NaN are left to xpow` and `symbolic_simple › constants › a cast of an infinity or a NaN to an integer, which has no value, stays`. |
| CPython's frame introspection and node cache in the `DEBUG` print of `codegen/__init__.py`'s `lower_sink_to_linear`: the file and line of the caller outside tinygrad (`inspect.stack`), and the number of nodes interned (`len(UOpMetaClass.ucache)`) | an accident of the host language: OCaml has neither frame introspection nor an inspectable node table. The print keeps the kernel count, the time, the cache hit and the key. |
| openpilot's `pm_fold_moved_after` pass and its `found_after` rule in `codegen/prepare.py` | a workaround for openpilot's models, which raven does not run. |
| The settings `OPENPILOT_HACKS` and `FLOAT16` of `helpers.py` | they gate openpilot's `pm_fold_moved_after` pass (`codegen/prepare.py`), excluded with it. |
| The setting `CAPTURING` of `helpers.py` | its reader, jit capture in `Tensor.realize` (`tensor.py`), is the caller's: it passes `Jit.jit_lower` the schedule it made. |
| `GlobalCounters` and the setting `MAX_BUFFER_SIZE` of `helpers.py` | they are read where kernels run and buffers are allocated, which is `tolk.engine`'s (see D3). |
| The setting `ALLOW_DEVICE_USAGE` of `helpers.py`, and the contexts that set it (`do_to_program` in `codegen/__init__.py`, `apply_opts` in `codegen/opt/postrange.py`, `_init_worker` in `engine/worker.py`, `__call__` in `function.py`) | the guard is structural: tolk cannot open a device. |
| The other settings of `helpers.py` whose readers are not ported: `IMAGE`, `JIT`, `WINO`, `TRAINING`, `LRU`, `FUSE_OPTIM`, `USE_ATOMICS`, `CAPTURE_PROCESS_REPLAY`, `NULL_ALLOW_COPYOUT`, `VIZ`, `PROFILE`, `SLOP`; the `PYTEST_XDIST_WORKER_COUNT` share of `PARALLEL`'s default; the `{DEV}_CC` migration check, and the `{DEV}_{RENDERER}` one of `select_renderer` in `device.py` | image paths, the `Tensor` frontend and `TinyJit`, rig's allocators, `nn`, the models of `llm/`, process replay, the NULL device, viz and profiling are excluded above; raven never read `{DEV}_CC` or `{DEV}_{RENDERER}`. |

## Tests and divergences

`test/README.md` describes the suites, how they run and the goldens
recorded from tinygrad. `DIVERGENCES.md` lists every place where tolk
differs from tinygrad and why, and `test/REGRESSIONS.md` the tests of tinygrad
that have no counterpart in tolk.

## Benchmarks

`bench/bench_tolk.exe` times the compiler one stage at a time: preparing,
the kernel graph, the schedule, codegen, linearizing and rendering, for the
CPU's C renderer, and, as `warm`, what a later process does instead: reading
the schedule and the programs back from the disk cache. Its programs are graphs recorded from tinygrad for the
`Prepare` suite (`test/codegen/prepare`), among them a block of gpt-oss
prefilling and decoding. `bench/tolk.thumper` is its baseline. Run it with
`dune build --profile release @packages/tolk/bench/bench`, or directly from
`_build`, never through `dune exec`.
