# Regressions

The tests of tinygrad that have no counterpart in tolk, each with why. tolk's
suites state what its interfaces promise, and a generator's head says what of
tinygrad its goldens come from. `README.md`'s Exclusions list the code of
tinygrad that tolk leaves out.

When the pin moves, `gen/record.py tests OLD` lists the tests of tinygrad that
were added, changed or removed, less those below. Each of the others is read:
it is kept by a test of tolk, or gets a row here. Most of `runtime/` realizes
tensors on a device. Such a test has no row, since what it checks may be a rule
of the compiler, which a suite then states of the kernel.

A row names files, then their classes and tests: a class or a test alone is of
the file or the class before it. A file or a class stands for all its tests.

## Out of scope

| Left out | Tests |
|---|---|
| The `Tensor` surface, which is nx and rune's lowering | `null/test_hashing.py::TestKeccak::test_shape_keeping`; `null/test_dtype.py::TestCastConvenienceMethod::test_method`, `TestBitCast::test_shape_change_bitcast_exceptions`; `null/test_dtype_spec.py::TestTypeSpec::test_bool_ops`, `test_functions_return_index`, `test_tensor_indexing_returns_same_dtype`, `test_gather_returns_same_dtype`, `test_attention_returns_same_dtype`, `TestAutoCastType::test_sum`, `test_broadcast_scalar`, `test_pad_scalar`, `test_sort`, `test_int_div_int`, `test_mean`, `test_cumsum`, `test_cumsum_empty`, `test_matmul`, `test_linear`, `test_where_no_scalar`, `test_where_one_scalar`, `test_where_two_scalars`, `test_where_non_bool_cond_raises`, `test_maximum`, `test_maximum_const`, `test_div`, `test_div_const`; `null/test_dtype_weak.py::TestWeakPromotion::test_rand_requires_concrete`, `test_reduce_strips_weakness`, `test_broadcasted_keeps_const_weak`, `test_div_sub_operand_kept_weak`, `test_changed_rows`, `test_unchanged_rows`, `test_dot_defers_weak`, `test_weak_transcendentals`, `test_null_lowering`, `test_computed_float_index_lowers`, `TestWeakStorageBoundary::test_weak_has_no_storage`; `null/test_tensor_uop_mixin.py::TestTensorUOpBinop::test_div_sum_by_sum`, `test_isclose`, `TestTensorUOpGetitem`, `TestTensorUOpCumalu`, `TestTensorUOpCumMinMax`, `TestTensorUOpArgMinMax`, `TestTensorUOpSequential`, `TestTensorUOpOneHot`, `TestTensorUOpSort`, `TestTensorUOpAllclose`, `TestTensorUOpRand`, `TestTensorUOpGather`, `TestTensorUOpInterpolate`, `TestTensorUOpLoss`, `TestTensorUOpScatter`, `TestTensorUOpScatterReduce`, `TestTensorUOpMaskedSelect`, `TestTensorUOpNonzero`, `TestTensorUOpPool`, `TestTensorUOpConv2d`, `TestTensorUOpHashing`, `TestTensorUOpEinsum`, `TestTensorUOpSoftmax`, `TestTensorUOpQR`, `TestTensorUOpSVD`, `TestTensorUOpCreation::test_full`, `test_full_kwargs`, `test_full_symbolic_fill`, `test_zeros`, `test_ones`, `test_invalids`, `test_arange`, `test_arange_empty`, `test_arange_step`, `test_linspace`, `test_linspace_one_step`, `test_eye`, `test_eye_rect`, `test_triu`, `test_triu_diagonal`, `test_tril`, `test_tril_diagonal`; `null/test_tensor_uop_mixin.py::test_threefry`, `test_threefry_random_bits`; `null/test_const_folding.py::TestMovedConstFolding`, `TestReduceOpsConstFolding::test_sum_output_dtype`; `runtime/test_const_folding.py::TestMovedConstFolding`, `TestReduceOpsConstFolding`; `runtime/test_ops.py::TestOps::test_nll_loss_unbatched`; `runtime/test_setitem.py::TestSetitem::test_setitem_reshape_only_view`, `TestAssignBitcast::test_setitem_through_bitcast`; `runtime/test_disk_tensor.py::TestSafetensors::test_column_to_cpu`, `test_bitcast_contiguous_to_cpu`; `device/cpu/test_custom_kernel.py::TestCustomKernel::test_simple_from_source`, `test_simple_from_source_alt`; `runtime/test_assign.py::TestAssign::test_assign_reshape` |
| `Tensor`'s random numbers, which are nx's `Rng` and its keys rune's | `runtime/test_randomness.py::TestRandomness::test_threefry_against_reference_full`, `test_threefry_tensors_cnt`; `runtime/test_jit.py::TestJit::test_jit_v_nojit_random_regen`, `test_jit_random_after_unrealized_random`, `TestJitRandom::test_jit_rangeify` |
| `TinyJit` as a decorator of `Tensor` functions: rune's compiled call traces, checks its keys and raises `Jit_error` | `null/test_jit.py::TestJit::test_nothing_jitted`, `test_jit_shape_views_mismatch`, `test_jit_shape_views_mismatch_alt`, `test_jit_duplicate_fail`, `test_jit_output_non_tensor_fail`, `test_jit_schedules_in_realize_context`; `runtime/test_jit.py::TestJit::test_simple_jit_reset`, `test_simple_jit_norealize_list`, `test_simple_jit_norealize_dict`, `test_kwargs_jit`, `test_array_jit`, `test_method_jit`, `test_jit_zero_does_not_jit`, `test_jit_not_capturing`, `test_jit_init_empty`, `test_jit_const_input`, `test_jit_deviceless_compute_input`, `test_jit_output_clone`, `TestJitInsideJit::test_jit_jit_error`; `runtime/test_symbolic_jit.py::TestSymbolicJit::test_jit_symbolic_shape_mismatch`; `runtime/test_jit_footguns.py::TestJitFootguns::test_output_buffer_workaround`, `test_python_constants_frozen`, `test_unrealized_const_input_error`, `test_conditional_branches_frozen`, `test_positional_kwargs_cannot_mix`, `test_class_method_shared_across_instances`, `test_side_effects_only_during_capture`, `test_item_creates_unrealized_return`, `test_item_bakes_in_values`, `test_tolist_bakes_in_values`, `TestJitCorrectBehavior::test_kwargs_order_doesnt_matter` |
| Differentiation, which is rune's | `null/test_tensor_uop_mixin.py::TestTensorUOpGradient`; `runtime/test_flip.py::TestFlip::test_gradient`, `test_symbolic_gradient`, `test_partial_store_gradient`; `runtime/test_call.py::TestCallSchedule::test_deviceless_call_keeps_grad_fxn`; `runtime/test_custom_kernel.py::TestCustomKernelArgs::test_captured_scalar_grad` |
| The multi-device rewrite and `AxisType.DEVICE` | `null/test_multitensor.py`; `runtime/test_multitensor.py`; `null/test_allreduce.py`; `runtime/test_custom_kernel.py::TestCustomKernelSharded`, `TestUnshardIndex`, `TestUnshardAlu`, `TestUnshardStore`; `runtime/test_custom_kernel.py::test_sharded_add_one`; `runtime/test_assign.py::TestMultiAssign`; `null/test_tensor_uop_mixin.py::TestUOpEmpty::test_empty_like_sharded_to_single_device` |
| Command queues, which are rig's | `null/test_hcq2.py`; `runtime/test_hcq2.py::TestHCQ2Schedule::test_map_cpu_buffer_preserves_contents`; `runtime/test_wait_loop.py::TestVolatileLoops::test_async_wait_ext` |
| Devices, their allocators and the loading of programs, which are rig's and `tolk.engine`'s | `null/test_device.py::TestDevice::test_run_as_module`, `test_nonexistent_iface`, `test_dev_id_out_of_range`, `test_old_device_env_raises`, `test_set_device_default_raises`, `test_dev_contextvar`, `test_old_renderer_env_raises`, `TestRunAsModule`; `null/test_elf.py::TestElfLoader::test_clang_jit_compiler_external_raise`, `test_load_clang_jit_strtab`, `test_link`; `device/metal/test_metal.py::TestMetal::test_alloc_oom`, `test_failed_newLibraryWithData`, `test_free`; `runtime/test_buffer.py::TestBuffer::test_free_cache_reentrant`; `runtime/test_profiler.py::TestProfiler::test_profile_copyin`, `test_profile_multiops`, `test_profile_multidev`, `test_cpu_profile`, `test_profile_multidev_transfer`, `test_profile_graph`, `TestSimpleProfiler::test_profiler` |
| The renderers for LLVM, PTX, the null and Python devices, WebGPU, CL, QCOM and DSP, with images | `device/amd/test_llvm.py`; `null/test_device.py::TestDevice::test_null_cast_all_dtypes`, `test_env_overwrite_default_compiler`; `runtime/test_renderer_failures.py::TestRendererFailures`; `device/nv/test_renderer_failures.py`; `null/test_custom_kernel.py::TestCustomKernel::test_index_wmma_after_range`; `runtime/test_schedule.py::TestLimitBufs::test_limit_bufs_mixed_device`; `null/test_simplify_valid_idx.py::TestImageSimplification`, `TestImageStore` |
| z3 | `null/test_validate_oob.py::TestValidateOOB::test_shl`, `test_or`, `test_or_negative`, `test_float_cast_in_index`, `test_bitcast_in_index`, `test_load_from_shrink_as_index`, `TestShiftBounds` |
| The pattern compiler and the tracking of matches | `null/test_pattern_matcher.py::TestUPatCompile::test_double`, `test_single`, `test_xpx`, `test_xp0`, `test_bool`, `test_single_c`, `test_range_named`, `TestPatternMatcher::test_global_defined_after_matcher`; `null/test_uops.py::TestUPatHelpers::test_location` |
| viz | `null/test_viz.py` |
| `parse_uir` and `UOp.template` | `null/test_uir_render.py::TestParseUIR::test_studentgrad_syntax`, `test_errors`, `TestSSARender::test_gemm_pre_rangeify`, `test_conv_kernel_graph`, `test_conv_noopt`, `test_gemm_kernel_graph`, `test_const_typing`, `test_where_max_bool`, `test_complex_programs`, `test_bound_variable`, `test_buffer_in_call_body`, `test_program`, `test_nan_pattern`, `test_template_param`, `test_multi_device`, `test_amd_instructions` |
| Pickling | `null/test_uop_symbolic.py::TestSymbolicPickle` |
| Helpers of Python or of the frontend | `null/test_helpers.py::TestMergeDicts`, `TestCount`, `TestFetch`, `TestFullyFlatten`, `TestMemoryview::test_from_mv_to_mv`, `TestGetShape`, `TestGetBits`, `TestArgFix`, `TestWordWrap`, `TestIsNumpyNdarray`, `TestDisableGC::test_recursive_decorator`, `TestCeilDiv::test_float`; `null/test_tqdm.py`; `null/test_disk_cache.py::DiskCache::test_decorator`; `null/test_uop_graph.py::TestUOpGetItem`; `null/test_tensor_uop_mixin.py::TestTensorUOpClone`, `TestUOpEmpty::test_empty_like_dtype_override` |
| Tests that tinygrad skips or expects to fail | `null/test_linearizer.py::TestLinearizerRenderers::test_upcast_with_locals_cpu`; `runtime/test_linearizer.py::TestLinearizer::test_cast_back_and_there`; `null/test_uops.py::TestUOpMethod::test_compare_alu_same_src_different_arg`; `null/test_uops_stats.py::TestMemoryCount::test_add_slice`; `runtime/test_assign.py::TestAssignOrdering::test_war_reader_of_disjoint_slice` |
| Timing benchmarks | `external/external_test_schedule_scaling.py` |

## For a reason of their own

| Tests | Why |
|---|---|
| `null/test_helpers.py::TestContextVars::test_assignment_across_modules` | a setting has no assignment; only `context` changes its value |
| `null/test_helpers.py::TestContextVars::test_unknown_param_to_context` | a binding holds the setting itself, so an unknown setting cannot be named |
| `null/test_helpers.py::TestCeilDiv::test_symbolic`, `test_symbolic_negative_offset` | `ceildiv` on nodes has no reader among the ported files |
| `null/test_helpers.py::TestPolyN::test_float` | tolk builds polynomials as nodes only (`Transcendental.poly_n`) |
| `null/test_helpers.py::TestCStyleDivMod` | `cdiv` and `cmod` are not ported: `Ops.exec_alu` divides constants as C does |
| `null/test_disk_cache.py::DiskCache::test_ret` | `put` returns `unit`; the value it returned served the decorator, which is not ported |
| `null/test_disk_cache.py::DiskCache::test_non_str_key`, `test_dict_key` | keys are strings, which callers encode (D8) |
| `null/test_device.py::TestDevVar::test_target`, `TestDevice::test_env_online` | a target follows from the device alone, and there is no `DEV` (D95) |
| `null/test_device.py::TestDevice::test_compiler_autodetect_fallback` | each device has one ported renderer, so there is no fallback; a renderer that fails gives its own message |
| `null/test_device.py::TestCompiler::test_device_compile` | it realizes a tensor on a device |
| `null/test_dtype.py::TestToDtype::test_dtype_to_dtype`; `null/test_tensor_uop_mixin.py::TestTensorUOpCast::test_cast_str_dtype`, `TestTensorUOpBitcast::test_bitcast_str_dtype`, `TestUOpEmpty::test_empty_dtype_string` | types are `Dtype.t` values; reading a name is `Dtype.of_string` |
| `null/test_dtype.py::TestInvalidSingleton::test_singleton`, `test_pickle` | `Invalid` is a constant constructor, one value by construction, and nothing is pickled |
| `runtime/test_dtype.py::TestFp8sConversions::test_native_fp8_conversions`; `runtime/test_tensor_cores.py::TestTensorCores::test_tensor_cores_fp8_signed` | their sources and cores are held by goldens; a run on `gfx1201` hardware is pending |
| `null/test_uop_graph.py::TestGraphRewrite::test_no_dedup_args`; `null/test_uop_symbolic.py::TestSymbolic::test_variable_divmod` | a variable's bounds are values (`Dtype.value`), so a node cannot be one |
| `null/test_uops.py::TestConstFloatEq::test_nan_eq_ne_agree`, `test_invalid_eq_defers_to_reflected` | constants compare with `Dtype.equal_const` |
| `null/test_tensor_uop_mixin.py::TestTensorUOpPad::test_pad_circular`, `test_pad_circular_zero_after`, `test_pad_reflect`, `test_pad_reflect_negative`, `test_pad_replicate`, `test_pad_replicate_negative` | only constant padding is kept |
| `null/test_tensor_uop_mixin.py::TestUOpEmpty::test_empty_direct_singleton_tuple_device` | a device is named, never parsed or rewritten (D6) |
| `null/test_dtype_spec.py::TestTypeSpec::test_set_dtype_default`, `TestUnitTypeSpec::test_default_dtype_context` | the default types are constants (D114) |
| `runtime/test_schedule.py::TestLimitBufs::test_limit_bufs_arange_condition`, `test_limit_bufs_cat`, `test_limit_bufs_sum` | no target limits the buffers of a kernel (D114) |
| `null/test_transcendental.py::TestTranscendentalSchedule` | fusion is the scheduler's; tolk has no `TRANSCENDENTAL` (D114), and the rewrite it forces is `patterns_none_float.golden` |
| `runtime/test_transcendental.py::TestTranscendentalVectorized::test_exp2_vectorized`, `test_log2_vectorized`, `test_sin_vectorized` | vector widths are the devectorizer's; the scalar values are `values.golden` and the accuracy properties |
| `null/test_uops.py::TestAssembly::test_mulacc_shl` | a product and a sum round apart (D25) |
| `null/test_uops_stats.py::TestMemoryCount::test_copyout` | the estimate of a copy is `Hcq2.estimate_uop`'s |
| `null/test_uops_stats.py::TestUOpsStatsMatmulHalf` | counters of a run on the PYTHON device; `Estimates.of_uops` counts a tensor core's product |
| `null/test_linearizer.py::TestLinearizer::test_const_table_even_index` | a gather from a constant tensor to the null device; `stack_select_noopt` checks the tree it reaches |
| `runtime/test_call.py::TestCallInKernel::test_linker` | tolk inlines every body (D174) |
| `null/test_uop_graph.py::TestUOpGraph::test_devectorize_derives_lane_dtype`, `test_devectorize_zero_sized_scalar_expand` | the devectorizer is internal to `Codegen`; every lowering runs it |
| `runtime/test_custom_kernel.py::TestCustomKernel::test_explicit_stage_free_range_local`, `test_explicit_stage_no_range_local` | the CPU, whose programs the schedule goldens record, has no workgroup memory; `stage_in_thread_range` lowers a local stage |
| `null/test_encodings.py::TestEncodingsX86::test_rsp_index_address` | an address states that it has no index, and `X86.assemble` refuses an index in `rsp` |
| `null/test_encodings.py::TestEncodingsX86::test_16bit_legacy_encoding` | no row extends to 16 bits, since the upper bits of a register that holds 16 are unspecified |
| `external/external_test_tlsf.py`; `external/external_fuzz_tlsf.py` | no allocator gives addresses (D477) |
| `external/external_uop_gc.py` | it clears `functools.cache`; `Indexing.memo` keeps its graphs until the memo is dropped, which no test observes |
| `runtime/test_jit.py::TestJitPrune::test_prune_w_reused_scratch`, `test_prune_input_view`, `test_prune_variable`, `test_prune_mstack_input` | rune never runs a capture's kernels once: the values they compute are captures, which the compiled function holds |
| `null/test_schedule.py::TestSchedule::test_detach_assign`, `test_contiguous_backward_assign` | `Spec.tensor` requires a graph without these nodes; `detach_prepared.golden` and `contiguous_backward_prepared.golden` hold those they leave |
| `null/test_hcq2.py::TestHCQ2Schedule::test_a_copy_waits_for_the_kernel_when_the_scalar_is_first` | rig orders work by the memory it reads and writes, and a scalar holds none |
| `null/test_hcq2.py::TestHCQ2Link::test_eager_templates_compile_once` | the engine keeps no cache of links, and rune keeps its programs by key |

## In part

Tests that a suite of tolk keeps but for a part. `tests` lists them.

| Tests | Left out | Why |
|---|---|---|
| `null/test_dtype_spec.py::TestHelpers::test_from_py` | `None`, `{}` and `set()` | a `const` holds only literals, so the type checker rejects them |
| `null/test_uop_symbolic.py::TestUOpResolve::test_weak_const` | the float half | no reader: a constant is read by its value |
| `null/test_uop_symbolic.py::TestSymInfer` | the divisions by 0 | `Shape.sym_infer` simplifies first, and a simplification keeps a value only where no divisor is 0 |
| `null/test_validate_oob.py::TestValidateOOB::test_or_in_mask`, `test_xor_in_mask`, `test_float_cast_in_mask`, `test_bool_cast_in_mask`, `test_load_as_index`, `test_load_bool_as_mask` | that the access passes | z3 proves it; tolk has no solver, and `bounds.golden` refuses it |
| `null/test_uop_vmin_vmax.py::TestVminVmaxDivMod` | the empty range's quotient and remainder | a node that takes no value may have a `vmin` above its `vmax` |
| `null/test_uops.py::TestDTypeFromUOp::test_const_dtype_from_value` | the tuple | no constant is a tuple |
| `null/test_uops.py::TestDTypeFromUOp::test_const_default_dtype_is_derived` | the check under `SPEC=2` | construction checks no specification (D139) |
| `null/test_uops.py::TestUOpMethod::test_replace` | the unknown field | labelled arguments make it a type error |
| `null/test_dtype_weak.py::TestWeakPromotion::test_weak_int_binop` | `type_verify` of a list | every caller passes a graph, and a one-node list is the node's graph with sources that pass |
| `runtime/test_dtype.py::TestUint64DType::test_uint64_cast_float_rounds_once`, `test_uint64_cast_double_rounds_once` | the native runs | they run tinygrad's x86 renderer; tolk's conversions are the Selection suite's |
| `null/test_device.py::TestDevice::test_nonexistent_renderer` | the suggested name | `select_by_name`, which suggests it, is not ported |
| `runtime/test_ops.py::TestOps::test_squeeze` | a sequence of axes | `Shape.squeeze` takes one axis or all, and several are one reshape |
| `runtime/test_kernel_opts.py::TestKernelOpts::test_padto_arg` | `True` | an `Opt.t`'s fields are integers |
| `null/test_encodings.py::TestEncodingsX86::test_write_mem`, `test_two_address_load`, `test_disp_imm_same_value` | all but the stored immediate | no row folds a load or a store into another instruction |
| `null/test_memory_planner.py::TestMemoryPlanner::test_very_big_buffers` | sizes past OCaml's `int` | storage sizes are `int` |
| `runtime/test_jit.py::TestJitPrune::test_simple_prune`, `test_prune_w_copy_correct`, `test_prune_w_independent_copy_correct` | the pruning | rune never runs a capture's kernels once: the values they compute are captures, which the compiled function holds |
| `runtime/test_jit.py::TestJitFree::test_free_intermediates` | the freeing | a linked schedule holds its arenas while it is reachable |
| `runtime/test_jit.py::TestJit::test_global_counters_jit` | the counters | a run's work is its `DEBUG=2` lines |
| `runtime/test_jit_footguns.py::TestJitFootguns::test_intra_kernel_output_input_aliasing` | the copy of the aliased input | a program writes no input but consumed storage, which rune copies first where it cannot lend it |
