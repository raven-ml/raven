# Regressions

Each module's section maps every relevant case of tinygrad's tests for the
module's file to the test that keeps its behaviour, or to the reason it is
dropped. A row names its source as `tinygrad: <file>::<class>::<test>`, and its
outcome as the test's path (`<suite> › <group> › <test>`) or as
`dropped: <reason>`. A module's section starts when its test pass does.

## Helpers

The suite is `Tolk.Helpers` (`helpers/test_helpers.ml`), written `Helpers`
below, and that of the settings, which tinygrad keeps in `helpers.py`, is
`Tolk.Setting` (`setting/test_setting.ml`), written `Setting`.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_helpers.py::TestContextVars::test_cannot_recreate | a name is declared once | Setting › constructors › raise on a name declared before, whatever the setting's type and reach |
| tinygrad: null/test_helpers.py::TestContextVars::test_new_var_inside_context | a declaration inside a context outlives it | Setting › constructors › raise on a name declared inside a context that has ended |
| tinygrad: null/test_helpers.py::TestContextVars::test_value_across_modules | the registry is one per process, whatever module declares | Setting › constructors › raise on the name of a library setting |
| tinygrad: null/test_helpers.py::TestContextVars::test_assignment_across_modules | assigning `.value` directly | dropped: a setting has no assignment; only `context` changes its value |
| tinygrad: null/test_helpers.py::TestContextVars::test_unknown_param_to_context | `Context` refuses an unknown name | dropped: a binding holds the setting itself, so an unknown setting cannot be named |
| tinygrad: null/test_helpers.py::TestContextVars::test_nested_context | nested contexts restore in order | Setting › context › restores nested bindings in order; Setting › context › binds within its extent and restores after it, returned or raised |
| tinygrad: null/test_helpers.py::TestContextVars::test_decorator | `Context` as a decorator | Setting › context › binds a setting for the extent of its function (`context` takes the function) |
| tinygrad: null/test_helpers.py::TestContextVars::test_decorator_recursive | recursive contexts restore | Setting › context › restores recursive bindings |
| tinygrad: null/test_helpers.py::TestContextVars::test_context_exit_reverts_updated_values | exit restores the value before entry, not the initial one | Setting › context › restores nested bindings in order |
| tinygrad: null/test_helpers.py::TestAllSame (4 tests) | `all_same` on empty, one, equal, unequal | Helpers › Integers and lists › all_same is true iff every element equals the first |
| tinygrad: null/test_helpers.py::TestMergeDicts::test_merge_dicts | `merge_dicts` | dropped: not ported, `Map.union` (README exclusions) |
| tinygrad: null/test_helpers.py::TestStripParens (7 tests) | `strip_parens` on nested, casted, unmatched and one-sided parentheses | Helpers › Terminal text › strip_parens strips each text as its golden states (`text.golden`, every input of the class) |
| tinygrad: null/test_helpers.py::TestProd::test_empty | `prod ()` is 1 | Helpers › Integers and lists › prod is the product of the elements, 1 if there are none (example `[]`) |
| tinygrad: null/test_helpers.py::TestProd::test_ints | `prod` multiplies | Helpers › Integers and lists › prod is the product of the elements, 1 if there are none (example `[2; 3; 5]`) |
| tinygrad: null/test_helpers.py::TestProd::test_variable, test_variable_order | `prod` over symbolic integers | dropped: `prod` is on `int`; the product of symbolic integers belongs to `Ops` (README exclusions) |
| tinygrad: null/test_helpers.py::TestRoundUp::test_round_up | `round_up` on negative and positive numbers | Helpers › Integers and lists › round_up keeps a multiple and rounds up a negative number; Helpers › Integers and lists › round_up is the least multiple of a positive amt at least num, as its golden states |
| tinygrad: null/test_helpers.py::TestCeilDiv::test_int | `ceildiv` on integers | Helpers › Integers and lists › ceildiv rounds num / amt up, as its golden states (`division.golden`) |
| tinygrad: null/test_helpers.py::TestCeilDiv::test_symbolic, test_symbolic_negative_offset | `ceildiv` on UOps | dropped: `ceildiv` on nodes has no reader among the ported files; `Helpers.ceildiv` is on integers |
| tinygrad: null/test_helpers.py::TestCeilDiv::test_float | `ceildiv(3, 0.6)` is 5 | dropped: a float `ceildiv` serves `Tensor.arange`, the frontend (README); `Helpers.ceildiv` is on integers |
| tinygrad: null/test_helpers.py::TestCount (2 tests) | `count` and its pickling | dropped: not ported, a counter reference (README exclusions) |
| tinygrad: null/test_helpers.py::TestFetch (9 tests) | `fetch` | dropped: url fetch is not ported |
| tinygrad: null/test_helpers.py::TestFullyFlatten (2 tests) | `fully_flatten` | dropped: not ported, it serves Python's typing (README exclusions) |
| tinygrad: null/test_helpers.py::TestMemoryview::test_from_mv_to_mv | `from_mv`, `to_mv` | dropped: the ctypes helpers are not ported (README exclusions) |
| tinygrad: null/test_helpers.py::TestGetShape (2 tests) | `get_shape` | dropped: not ported (README exclusions) |
| tinygrad: null/test_helpers.py::TestPolyN::test_uop | `polyN` of a node, by Horner's rule from the first coefficient | `Transcendental.poly_n`, private: Tolk.Transcendental › xexp2 › builds the graph its golden states › `xexp2_*.golden`, whose polynomial it builds; Tolk.Transcendental › functions › compute each value their golden states › `values.golden` (its xexp2 rows) |
| tinygrad: null/test_helpers.py::TestPolyN::test_float | `polyN` of a float | dropped: tolk builds polynomials as nodes only (`Transcendental.poly_n`) |
| tinygrad: null/test_helpers.py::TestTimeToStr (7 tests) | `time_to_str` units, boundaries and width | Helpers › Terminal text › time_to_str writes each duration as its golden states (`durations.golden`, every input of the class) |
| tinygrad: null/test_helpers.py::TestCStyleDivMod (4 tests) | `cdiv` and `cmod` by positive and negative divisors | dropped: `cdiv` and `cmod` are not ported (README); `Ops` divides constants as C does on `Dtype.value`, `O › exec_alu › computes each operation as exec_alu_values.golden states › exec_alu_values.golden` (the `Ops.TRUNCDIV` and `Ops.TRUNCMOD` rows) |
| tinygrad: null/test_helpers.py::TestGetBits (5 tests) | `getbits` | dropped: not ported, no reader (README exclusions) |
| tinygrad: null/test_helpers.py::TestArgFix (4 tests) | `argfix` | dropped: not ported (README exclusions) |
| tinygrad: null/test_helpers.py::TestWordWrap (4 tests) | `word_wrap` | dropped: not ported, no reader (README exclusions) |
| tinygrad: null/test_helpers.py::TestIsNumpyNdarray (4 tests) | `is_numpy_ndarray` | dropped: not ported (README exclusions) |
| tinygrad: null/test_helpers.py::TestDisableGC::test_recursive_decorator | `disable_gc` | dropped: not ported (README exclusions) |
| tinygrad: null/test_disk_cache.py::DiskCache::test_putget | put, get, put again | Helpers › Diskcache › put replaces the value of a key; Helpers › Diskcache › behaves as a table of entries per table |
| tinygrad: null/test_disk_cache.py::DiskCache::test_putcomplex | a structured value reads back | Helpers › Diskcache › get reads back any key and value put (values are strings, D8) |
| tinygrad: null/test_disk_cache.py::DiskCache::test_getotherprocess | another process reads an entry | Helpers › Diskcache › another process reads an entry put back |
| tinygrad: null/test_disk_cache.py::DiskCache::test_putotherprocess | an entry put by another process | Helpers › Diskcache › an entry put by another process reads back |
| tinygrad: null/test_disk_cache.py::DiskCache::test_no_table | a table never written | Helpers › Diskcache › get is None for a table never written |
| tinygrad: null/test_disk_cache.py::DiskCache::test_ret | `diskcache_put` returns its value | dropped: `put` returns `unit`; the returned value served the `diskcache` decorator, which is not ported |
| tinygrad: null/test_disk_cache.py::DiskCache::test_non_str_key | an integer key equals its string | dropped: keys are strings (D8) |
| tinygrad: null/test_disk_cache.py::DiskCache::test_decorator | the `diskcache` decorator | dropped: not ported (README exclusions) |
| tinygrad: null/test_disk_cache.py::DiskCache::test_dict_key | keys of several columns | dropped: keys are strings, which callers encode (D8) |
| tinygrad: null/test_disk_cache.py::DiskCache::test_table_name | a table name with `:` and `-` | Helpers › Diskcache › behaves as a table of entries per table (table `test_gfx1010:xnack-`) |
| tinygrad: null/test_device.py::TestDevVar::test_parse | DEV parses targets and prints them back | Helpers › Target › of_string reads each target as its golden states; Helpers › Target › pp writes each target as its golden states (`targets.golden`, every input of the test); the DEV setting is dropped (D95): Setting › environment › DEV is read by no setting: a program starts whatever it holds |
| tinygrad: null/test_device.py::TestDevVar::test_target | the target of a device under DEV | dropped: a device's target follows from the device alone (D95) |
| tinygrad: null/test_device.py::TestDevVar::test_dev_arch_override | an arch in DEV reaches the renderer | dropped: the renderer belongs to `Device`'s suite, and there is no DEV (D95) |
| tinygrad: null/test_device.py::TestDevice::test_nonexistent_renderer | "did you mean: 'CLANG'" | dropped: `select_by_name` and its suggestion are not ported (README exclusions); the renderer lookup belongs to `Device`'s suite |
| tinygrad: null/test_device.py::TestDevice::test_null_cast_all_dtypes | a cast to every data type and back renders on the NULL device | dropped: the NULL device and its renderer are excluded |
| tinygrad: null/test_device.py::TestDevice::test_run_as_module | `python -m tinygrad.device` runs `device.py` again as a script | dropped: the device registry and `device.py`'s script are not ported (README exclusions) |
| tinygrad: null/test_device.py::TestCompiler (3 tests) | the compiler cache follows CCACHE | dropped: `Compiler` belongs to `Renderer`'s suite |
| tinygrad: null/test_hashing.py::TestKeccak::test_shape_keeping | `Tensor.keccak` | dropped: the `Tensor` surface; the frontend is nx |
| tinygrad: null/test_tqdm.py (all) | `tqdm` | dropped: not ported |

## Dtype

The suite is `Tolk.Dtype` (`dtype/test_dtype.ml`), written `D` below. A
golden check is a group named by its claim, over a table named after its
golden, and each of its rows is a test keyed by its input cells, such as
`D › Casts › truncate › rounds or wraps each value as its golden states ›
truncation.golden › dtype=dtypes.f16 value=65520.0`.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_dtype.py::TestEqStrDType::test_strs | a data type prints as `dtypes.<name>` | `D › Data types › have the properties each data type's golden row states › properties.golden` (column `dtype`) |
| tinygrad: null/test_dtype.py::TestEqStrDType::test_roundtrip | every data type, `void` and the weak ones included, reads back from what it prints | `D › Names and defaults › of_string › reads the name pp formats after dtypes.`; pickling dropped: nothing is pickled |
| tinygrad: null/test_dtype.py::TestToDtype::test_dtype_to_dtype | `to_dtype` returns a DType as is | dropped: `of_string` takes a string, and a `Dtype.t` needs no conversion |
| tinygrad: null/test_dtype.py::TestToDtype::test_str_to_dtype | a name reads as its data type | `D › Names and defaults › of_string › reads each name as its golden states › names.golden`; `D › Names and defaults › of_string › reads the name pp formats after dtypes.` |
| tinygrad: null/test_dtype.py::TestCastConvenienceMethod::test_method | `Tensor.half()` and friends | dropped: Tensor surface, rune's lowering |
| tinygrad: null/test_dtype.py::TestDtypeTolist::test_bfloat16 | bfloat16 rounds -60000, 1.5, 3.1, 60000 | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` (dtype=dtypes.bf16) |
| tinygrad: null/test_dtype.py::TestDtypeTolist::test_fp8 | 8-bit floats saturate ±30000 and round 3.1 | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` (dtype=dtypes.fp8e4m3, dtypes.fp8e5m2) |
| tinygrad: null/test_dtype.py::TestCanLosslessCast::test_can_lossless_cast | signed to unsigned is lossy, int8 to half lossless, int8 and uint8 to bfloat16 lossless, int16 to bfloat16 lossy, fp8e4m3fnuz to bfloat16 lossless, fp8e4m3 to fp8e4m3fnuz lossy | `D › Promotion › can_lossless_cast › is each pair's verdict as its golden states › lossless_cast.golden` |
| tinygrad: null/test_dtype.py::TestInvalidSingleton::test_singleton, test_pickle | `Invalid` is one object, also through pickle | dropped: `` `Invalid `` is a constant constructor, one value by construction, and nothing is pickled |
| tinygrad: null/test_dtype.py::TestBitCast::test_shape_change_bitcast_exceptions | a Tensor bitcast needs a shape its item sizes divide | dropped: Tensor shapes. The scalar rule is `D › Casts › bitcast › raises on data types of different item sizes` |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_is_int, test_is_unsigned_uints, test_is_unsigned_signed_ints, test_is_float, test_bf16_is_float, test_fp8s_are_float | the predicates | `D › Data types › have the properties each data type's golden row states › properties.golden` (columns `is_*`) |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_from_py | the data type of a literal and of a list of literals | `D › Literals › of_const › is each literal's data type as its golden states › of_const.golden`, `D › Literals › of_consts › is each list's data type as its golden states › of_consts.golden` |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_from_py (None, {}, set()) | a value that is no literal raises | dropped: a `const` holds only literals, so the type checker rejects them |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_dtype_range | `min` and `max` of every data type | `D › Data types › have the properties each data type's golden row states › properties.golden` (columns `min`, `max`) |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_float_to_fp16 | half rounds and overflows at 65520 | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` (dtype=dtypes.f16) |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_float_to_bf16 | bfloat16 rounding of torch's cases, overflow to ±inf | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` (dtype=dtypes.bf16) |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_float_to_bf16_nan | NaN of any payload stays NaN | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` (value=nan, -nan); `D › Casts › truncate › quiets a NaN of a float with infinities, keeping its sign and the top of its payload` (the `bf16` rows) |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_float_to_bf16_round | ties to even, through float32 | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` (values 0x3F807000, 0x3F80C000, 0x3F808000, 0x3F818000, 0x41238000, 0xC1468000 as floats); `D › Casts › truncate › rounds once to Bfloat16, to the nearest, ties to even`. tolk rounds a float to bfloat16 once, where tinygrad rounds through float32 first: the golden rows where the float32 step lands on a tie (1.0039062500000002, 1+2^-8+2^-40) are stated in code |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_float_to_bf16_boundary | rounding at the largest finite bfloat16 | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` (values 0x7F7F7FFF, 0x7F7F8000, 0x7F7FC000) |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_truncate_fp8e4m3, test_truncate_fp8e5m2 | 8-bit rounding matches torch, saturates, NaN on infinities; past the greatest value tolk gives e5m2's infinity and e4m3's greatest value, an infinity included (D508) | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden`; `D › Casts › truncate › is idempotent`; `D › Casts › truncate › past an 8-bit float's greatest value is Fp8e5m2's infinity from 61440 and Fp8e4m3's greatest value, an infinity included`; `D › Casts › truncate › rounds an 8-bit float's greatest value, the tie past it and an infinity`; `D › Casts › truncate › is monotone on floats` |
| tinygrad: null/test_dtype_spec.py::TestHelpers::test_finfo | `finfo` of the floats | `D › Literals › finfo › is each float's widths as its golden states › finfo.golden`; `D › Literals › finfo › raises outside floats` |
| tinygrad: null/test_dtype_spec.py::TestTypePromotion::test_self_promo_to_self | a data type bounds itself | `D › Promotion › least_upper › is a data type itself` |
| tinygrad: null/test_dtype_spec.py::TestTypePromotion::test_promo_resulted_higher_than_inputs | the bound is no lower than its inputs | `D › Promotion › least_upper › is each pair's bound as its golden states › least_upper.golden` |
| tinygrad: null/test_dtype_spec.py::TestTypePromotion::test_dtype_promo, test_weakint_promo, test_weakfloat_promo | the promotion table | `D › Promotion › least_upper › is each pair's bound as its golden states › least_upper.golden`; weakfloat outside `floats`: `D › Predicates and groups › are the lists their golden states › groups.golden` |
| tinygrad: null/test_dtype_spec.py::TestTypeSpec::test_set_dtype_default | DEFAULT_INT and DEFAULT_FLOAT select the defaults | `D › Names and defaults › default_int › is the integer DEFAULT_INT names`; `D › Names and defaults › default_float › is the float DEFAULT_FLOAT names` |
| tinygrad: null/test_dtype_spec.py::TestTypeSpec::test_bool_ops, test_functions_return_index, test_tensor_indexing_returns_same_dtype, test_gather_returns_same_dtype, test_attention_returns_same_dtype | result dtypes of Tensor operations | dropped: Tensor surface, rune's lowering |
| tinygrad: null/test_dtype_spec.py::TestAutoCastType::test_least_upper_float_input_is_float | a float keeps its type whatever the default | `D › Promotion › least_upper_float › is a float itself, whatever the default` |
| tinygrad: null/test_dtype_spec.py::TestAutoCastType::test_least_upper_float_input_is_int | an integer goes to the default float | `D › Promotion › least_upper_float › is the default float of an integer` |
| tinygrad: null/test_dtype_spec.py::TestAutoCastType::test_sum | the accumulator of each data type | dropped: `sum_acc_dtype` is not ported (README exclusions); rune's lowering picks a sum's accumulator |
| tinygrad: null/test_dtype_spec.py::TestAutoCastType::test_broadcast_scalar, test_pad_scalar, test_sort, test_int_div_int, test_mean, test_cumsum, test_cumsum_empty, test_matmul, test_linear, test_where_no_scalar, test_where_one_scalar, test_where_two_scalars, test_where_non_bool_cond_raises, test_maximum, test_maximum_const, test_div, test_div_const | result dtypes of Tensor operations | dropped: Tensor surface, rune's lowering. The table they rely on is `D › Promotion › least_upper › is each pair's bound as its golden states › least_upper.golden` |
| tinygrad: null/test_dtype_spec.py::TestUnitTypeSpec::test_default_dtype_context | a context overrides the defaults and restores them | `D › Names and defaults › default_float › is the float DEFAULT_FLOAT names`; the restoring is `Setting.context`'s, tested in the Helpers suite |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_float_unary_on_weakint_stays_weak | `least_upper_float weakint` is weakfloat | `D › Promotion › least_upper_float › is each data type's float as its golden states › projections.golden` (dtype=dtypes.weakint) |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion (every other test), TestWeakStorageBoundary, TestNoRedundantWide | how weak Tensors and UOps promote and commit | dropped: Tensor and UOp graphs, in the Uop_weak suite (L3) and rune's lowering |
| tinygrad: runtime/test_dtype_weak.py::TestWeakStorageBoundary::test_literal_beyond_any_int_raises | a literal no 64-bit integer holds raises | `D › Literals › of_consts › is each list's data type as its golden states › of_consts.golden` (consts=[18446744073709551616], [-9223372036854775809]); `D › Names and defaults › commit_int › is each pair of bounds' data type as its golden states › commit.golden` |
| tinygrad: runtime/test_dtype_weak.py (every other test) | weak values on a device | dropped: execution on a device, in the Uop_weak suite (L3) and rune's lowering |
| tinygrad: runtime/test_dtype.py::TestFp8sConversions::test_native_fp8_conversions | a device with native 8-bit floats converts every value as the reference does | dropped: the conversions run on a device (the executor); their HIP sources, `gfx1201` among them, are the Cstyle suite's; a run on `gfx1201` hardware is pending |
| tinygrad: runtime/test_dtype.py::TestFp8sConversions::test_min_max_representable | the extremes of an 8-bit float round-trip | `D › Data types › have the properties each data type's golden row states › properties.golden` (columns `min`, `max`); `D › Casts › to_bits › is undone by of_bits` |
| tinygrad: runtime/test_dtype.py::TestFp8sConversions::test_float_to_fp8e4m3, test_float_to_fp8e5m2, test_float_to_fp8e4m3fnuz, test_float_to_fp8e5m2fnuz and their _extreme_values | encoding matches torch's bytes, overflow and NaN | `D › Casts › to_bits › stores each narrow float as its golden states` (`truncation.golden`'s column `storage`) |
| tinygrad: runtime/test_dtype.py::TestFp8sConversions::test_fp8e4m3_to_float, test_fp8e5m2_to_float, test_fp8e4m3fnuz_to_float, test_fp8e5m2fnuz_to_float, test_smallest_normals | decoding every byte | `D › Casts › of_bits › decodes each word as its golden states › decode.golden`; `D › Casts › bitcast › gives back every word through an 8- or 16-bit float` |
| tinygrad: runtime/test_dtype.py::TestFp8sConversions::test_cast_of_zero | ±0.0 encode as 0 and 0x80, fnuz has no negative zero | `D › Casts › to_bits › stores each narrow float as its golden states` (`truncation.golden`'s rows of value=0.0, -0.0) |
| tinygrad: runtime/test_dtype.py::TestBFloat16DType::test_bf16 | 10000 rounds to 9984 | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` (dtype=dtypes.bf16 value=10000.0, -10000.0) |
| tinygrad: runtime/test_dtype.py::TestBitCast::test_bitcast_float_to_int32, test_bitcast_bf16_from_cast | float bits as an integer; bfloat16 1.0 read as half is 1.875 | `D › Casts › bitcast › reads each value's bits as its golden states › bitcasts.golden` (from=dtypes.f32 to=dtypes.i32 value=1.0; from=dtypes.bf16 to=dtypes.f16 value=1.0) |
| tinygrad: runtime/test_dtype.py::TestIntegerCast::test_narrow_then_widen, runtime/test_dtype.py::TestInt8DType::test_int8_to_uint8_negative, test_int8_to_uint16_negative, runtime/test_dtype.py::TestUint8DType::test_uint8_to_int8_overflow, runtime/test_dtype.py::TestUint16DType::test_uint16_to_int8_overflow, runtime/test_dtype.py::TestInt64DType::test_int64_to_uint32_to_int64 | integer casts wrap | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden`; `D › Casts › truncate › wraps an integer modulo two to its width` |
| tinygrad: runtime/test_dtype.py::TestDoubleDType::test_float64_to_float32_cast_inf | float32 overflows to inf | `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` (dtype=dtypes.f32 value=1e+39) |
| tinygrad: runtime/test_dtype.py::TestDType and its per-dtype subclasses, TestBitCast (subword and shape tests), runtime/test_dtype.py::TestInt8DType::test_bitcast_alt, TestUint64DType, TestBFloat16DTypeCast, TestFloatDType, TestDoubleDType (other tests), TestImplicitFunctionTypeChange, TestTensorMethod, TestDtypeUsage, TestOpsBFloat16 | casts, bitcasts and ALU on a device | dropped: execution on a device, in the codegen and runtime layers (L4-L7). The scalar rules they check against are the truncation, decode and bitcasts goldens |
| tinygrad: runtime/test_dtype.py::TestUint64DType::test_uint64_cast_float_rounds_once, test_uint64_cast_double_rounds_once | a uint64 past 2^53 converts to a float with one rounding | dropped: device runs of the x86 instruction renderer's conversion (README exclusions); the rounding is `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden`. Their emulated runs are `Tolk.Decomp_dtype`'s (`TestEmulatedUInt64DType`) |
| tinygrad: runtime/test_dtype_alu.py (every test but the twenty-one below) | device ALU results against numpy, rounded with `truncate` | dropped: execution on a device (L5-L7). The rounding reference it uses is `D › Casts › truncate › rounds or wraps each value as its golden states › truncation.golden` |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_unsigned_add_lt | an unsigned sum near its type's top wraps before a comparison reads it | `Tolk.Symbolic › sym › values › keeps an integer graph's value at its width, wrapping included` (row `an offset crosses a comparison only where neither side wraps`) |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_div_add_div_no_overflow | `(x // 2 + a) // 2` of a committed integer near its top | `Tolk.Shape › div_and_mod_symbolic › (x // c + a) // d stays for a committed x where x + a * c wraps`, `Tolk.Shape › div_and_mod_symbolic › rewrites (x // c + a) // d as its goldens state › divandmod/keep_nested_divisions_of_committed_integers.golden` |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_unsigned_mul_max | the maximum of an unsigned product that wraps | `Tolk.Symbolic › sym › values › keeps an integer graph's value at its width, wrapping included` (row `a factor leaves a maximum only where no product wraps`) |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_unsigned_wrap_bounds | the bounds of an unsigned sum, product, shift, negation and complement that wrap | `Tolk.Ops › vmin and vmax › of a committed integer that may leave its type are its type's`; `Tolk.Symbolic › sym › values › keeps an integer graph's value at its width, wrapping included` (row `a comparison folds from bounds only where they do not wrap`) |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_unsigned_narrow_wrap | each wrapping operation on an unsigned char or short wraps | `Tolk.Cstyle › clang › on the host › wraps each operation on unsigned chars`; `› a kernel over a narrow type wraps and rounds as the interpreter` |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_unsigned_const_canonical | an unsigned constant holds its type's value, and so do folds of it | `D › Data types › const › is each constant of each data type as its golden states › const.golden` (the unsigned types); `Tolk.Symbolic › sym › values › keeps an integer graph's value at its width, wrapping included` (rows `a weak operand is read at the width of the operation`, `a folded result is written at its width`, `nested maxima fold their constants at the width of the operation`) |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_div_div_no_overflow, test_add_add_no_overflow, test_neg_add_no_overflow, test_add_mul_no_overflow, test_add_lt_no_overflow, test_mul_mul_no_overflow, test_combine_terms_no_overflow | int32 folds near the type's bounds keep the device's values | D24: tolk folds at the width, `Tolk.Shape › values › (x // c1) // c2 stays where c1 * c2 wraps`; `Tolk.Symbolic › sym › values › keeps an integer graph's value at its width, wrapping included`, rows "an offset crosses a comparison only where neither side wraps", "a square of a product of constants", "like terms combine their factors at their width", "a folded result is written at its width"; `Tolk.Symbolic › sym › values › folds the square of a product to 0 where it wraps to 0 unsigned` |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_pow_one_keeps_dtype | `1 ** x` is 1 of `x`'s type | `Tolk.Shape › symbolic_simple › powers › 1 ** x is 1 of the power's type, and c ** x is exp2 (x * log2 c) for a positive finite c and a float x` |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_neg_zero, test_neg_add_half_zero, test_neg_add_signed_zero | a negated sum of signed zeros keeps the sign IEEE gives | D24's signed zeros: `Tolk.Symbolic › sym › values › keeps a float graph's value bit for bit` (row `a negated sum and complementary selections of signed zeros`) |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_reassociate_no_overflow | int32 sums and products regrouped near the type's bounds keep the device's values | D24: tolk computes committed integers at their width, `Tolk.Symbolic › sym › values › keeps an integer graph's value at its width, wrapping included`, rows "like terms combine their factors at their width", "an offset crosses a comparison only where neither side wraps" |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_float_reassociate | float sums, products and selections regrouped round and overflow as computed | D24's reassociation: `Tolk.Symbolic › sym › values › keeps a float graph's value bit for bit` (row `constants, like terms and selections of a sum regrouped`) (`x + x * -1` at `-1.`, `(x * -1) * y` at `-0.`, infinities and NaN) |
| tinygrad: runtime/test_dtype_alu.py::TestDTypeALU::test_fused_div_matches_unfused, test_fused_recip_const_matches_unfused | a product's quotient, a quotient's quotient and a product's reciprocal round as computed apart | `Tolk.Symbolic › sym › values › keeps a float graph's value bit for bit` (row `reciprocals of products and sigmoid forms`); tinygrad deleted the folds, which tolk had left out |
| tinygrad: runtime/test_invalid_tensor.py::TestInvalidTensor::test_where_reduce_identity | a sum, product and maximum of a selection by an Invalid take the reduction's identity in the failing lanes | `Tolk.Shape › symbolic_simple › invalid values › a gate on a reduction's operand that depends on its ranges selects the reduction's identity where it fails` |
| tinygrad: runtime/test_dtype_spec.py::TestTypeSpec::test_dtype_str_arg | "nonexistdtype" and "" name no data type | `D › Names and defaults › of_string › gives an error that names what is not a data type` (rows `"nonexistdtype"` and `""`) |
| tinygrad: runtime/test_dtype_spec.py (every other test) | dtypes of Tensor creation and reductions | dropped: Tensor surface, rune's lowering |

## Op

The suite is `Tolk.Op` (`uop/op/test_op.ml`).

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `uop/__init__.py` (no test file targets it) | `str` and `repr` of an operation are `Ops.<NAME>` | `Tolk.Op › pp › is Ops. followed by the name` and the golden's `op` column |
| tinygrad: `uop/__init__.py` (no test file targets it) | the enum's integer values order the toposort | `Tolk.Op › t › declares the golden's operations in the order of their values` |
| tinygrad: `uop/__init__.py` (no test file targets it) | `auto()` values are unique across every `FastEnum` subclass | dropped: OCaml variants of distinct types never compare equal; `X86Ops` belongs to the renderer's section |
| tinygrad: `null/test_pattern_matcher.py::TestUPatCompile::test_const_folding` | `GroupOp.ALU - {Ops.THREEFRY}` | `Tolk.Op › Set.diff › holds the operations of the first set not in the second` (its example `diff alu {Ops.THREEFRY}`); its compilation of the pattern is dropped with the other seven below |
| tinygrad: `null/test_pattern_matcher.py::TestUPatCompile` (7 other tests: `test_double`, `test_single`, `test_xpx`, `test_xp0`, `test_bool`, `test_single_c`, `test_range_named`) | the pattern compiler generates code for these patterns | dropped: the pattern compiler is excluded (README); patterns match directly, which the `O › Upat` group tests |
| tinygrad: `null/test_linearizer.py`, `runtime/test_linearizer.py`, `null/test_schedule.py`, `null/test_const_folding.py`, `null/test_dtype_weak.py`, `null/test_pattern_matcher.py` | `u.op in GroupOp.ALU` counts arithmetic | `Tolk.Op › Named sets › each holds the operations its column of the golden marks › ops.golden` (the ALU column); each test belongs to its own module's section |
| tinygrad: `null/test_graph_rewrite.py`, `null/test_uop_graph.py` | `UPat(GroupOp.All)` matches every operation | `Tolk.Op › Named sets › all is every operation`; each test belongs to its own module's section |
| tinygrad: `null/test_viz.py::TestViz::test_colored_label`, `test_colored_label_multiline`, `test_inf_loop` | PYLITERAL and REWRITE_ERROR nodes in the graph viewer | dropped: viz is excluded; `Tolk.Op › t › lacks only the golden's operations the README leaves out` |

## Ops

The suite is `Tolk.Ops` (`uop/ops/`), written `O` below. A golden
check is named after its golden, and a table golden's rows are tests keyed by
their input cells. Each graph golden is one test under the value it checks
and its claim. `L2` marks the mixin tests folded into this module.

Tests of tinygrad that run a later module's rewrites (`sym`, `symbolic`,
`full_rewrite`, `to_uops_list`, `pm_mops`, the renderers, `Estimates`) belong
to that module's section; each is listed here once, with its owner.

### tinygrad: null/test_uop_graph.py

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_uop_graph.py::TestTuplize::test_equality_is_identity | structural order is zero exactly on equal nodes | `O › compare_structure › is zero exactly on equal graphs` |
| tinygrad: null/test_uop_graph.py::TestTuplize::test_deep_shared_subgraphs | deep graphs differing at the bottom order both ways, quickly | `O › compare_structure › tells apart deep graphs that differ only at the bottom` |
| tinygrad: null/test_uop_graph.py::TestTuplize::test_does_not_retain_uops | the cached tuple does not keep nodes alive | `O › Identity › a node nothing references is collected`; `compare_structure` caches nothing |
| tinygrad: null/test_uop_graph.py::TestGraphRewriteConst (2 tests) | `sym` folds an index of a constant stack and a sum of stacks | Symbolic's section (`sym`); the index fold at construction is `O › index › of a stack by a weak integer literal is that source, a negative one counting from the end` |
| tinygrad: null/test_uop_graph.py::TestModularWraparound (6 tests, xfail) | `simplify` folds constants modulo the width | Symbolic's section (`simplify` with `symbolic`); the wrapping itself is `O › exec_alu › computes each operation as exec_alu_values.golden states › exec_alu_values.golden` |
| tinygrad: null/test_uop_graph.py::TestGraphRewrite::test_dedup | a rewrite keeps equal nodes shared | `O › graph_rewrite › keeps shared nodes shared` |
| tinygrad: null/test_uop_graph.py::TestGraphRewrite::test_no_dedup_args (xfail) | a node inside a variable's bounds | dropped: a variable's bounds are values (`Dtype.value`), so a node cannot be one |
| tinygrad: null/test_uop_graph.py::TestGraphRewrite::test_depth_2_late, test_triple, test_diamond, test_magic_4 | `simple_pm` folds to a fixed point | `O › Fixed_point › folds to a fixed point` |
| tinygrad: null/test_uop_graph.py::TestGraphRewrite::test_depth_2_fold | a rule's result is rewritten in turn | `O › Fixed_point › rewrites a node's result in turn` |
| tinygrad: null/test_uop_graph.py::TestGraphRewrite::test_commutative_work, test_consts_go_last_right_away, test_consts_go_last | `simplify` orders operands | Symbolic's section |
| tinygrad: null/test_uop_graph.py::TestUOpGraph::test_where_same_fold, test_where_const_fold | `simplify` folds selections and sums | Symbolic's section |
| tinygrad: null/test_uop_graph.py::TestUOpGraph::test_cast_alu_fold, test_double_cast_fold, test_bitcast_to_same_dtype_fold, test_sub_with_cast_folds, test_where_on_gated_load_fold, test_where_on_casted_gated_load_extra_cond_swapped, test_where_in_store_becomes_gate, test_load_idx_becomes_int, test_load_idx_no_math_on_loaded, test_fold_gated_load, test_fold_gated_load_local, test_fold_gated_store | the codegen pipeline folds kernels | Codegen's section (`full_rewrite`, `to_uops_list`) |
| tinygrad: null/test_uop_graph.py::TestUOpGraph::test_devectorize_derives_lane_dtype, test_devectorize_zero_sized_scalar_expand | devectorizing | Codegen's section |
| tinygrad: null/test_uop_graph.py::TestUOpGraph::test_gep_vec_const_fold | an index of a stack by a constant is its element | `O › index › of a stack by a weak integer literal is that source, a negative one counting from the end`; `O › group, index, end_, backedge, after, barrier, range and loop › build each node as kernel_nodes.golden states › kernel_nodes.golden` |
| tinygrad: null/test_uop_graph.py::TestUOpGraph::test_after_end | an end closes its range, and an after on it too; a group is the empty stack after its effects, and simplifies to it after each once | `O › ranges › is the node if a range, then those its sources run inside, minus those it closes` (the rows "an end of its range" and "an after ordered after an end"); `O › group › of several nodes is the empty stack ordered after them`; `O › group › of one effect twice simplifies to the empty stack after it once` |
| tinygrad: null/test_uop_graph.py::TestUOpGraph::test_external_call_preserves_ranges | a call to a function keeps its arguments' ranges | `O › ranges › is the node if a range, then those its sources run inside, minus those it closes` (the rows "a call to an external function" and "a call to an external function of a source") |
| tinygrad: null/test_uop_graph.py::TestUOpGraph::test_backedge_preserves_outer_range | a backedge closes its loop only | `O › ranges › is the node if a range, then those its sources run inside, minus those it closes` (the rows "a backedge" and "an after ordered after a backedge") |
| tinygrad: null/test_uop_graph.py::TestReduceCollapse (2 tests) | `pm_reduce_collapse`, `full_rewrite` | Codegen's section |
| tinygrad: null/test_uop_graph.py::TestMovementOps (2 tests) | `pm_mops` folds reshapes into indices | `Tolk.Prepare › pm_mops ›` "an index of a reshape's leading axes indexes its source when the trailing axes are kept" (`test_pm_mops_partial_reshape_index_removes_reshape`), "an index of a reshape whose trailing axes change is left as it is" (`…_suffix_mismatch_does_nothing`) |
| tinygrad: null/test_uop_graph.py::TestUOpGetItem (18 tests) | `UOp.__getitem__` | dropped: `__getitem__` is not ported (README exclusions); its shrink, permute and index are `Tolk.Shape › movement › builds each recorded graph as its golden states › movement.golden` and `O › group, index, end_, backedge, after, barrier, range and loop › build each node as kernel_nodes.golden states › kernel_nodes.golden` |
| tinygrad: null/test_uop_graph.py::TestUOpBroadcast::test_broadcast_row, test_broadcast_scalar, test_broadcast_symbolic_same_shape | elementwise operations broadcast shapes | `Tolk.Shape › shapes › an elementwise operation broadcasts its sources' shapes`; `Tolk.Shape › shapes › an elementwise operation keeps a symbolic shape` |
| tinygrad: null/test_uop_graph.py::TestUOpBroadcast::test_broadcast_axes | `broadcast_axes`, symbolic sizes, rejection | `Tolk.Shape › shapes › broadcast_axes is the axes broadcasting adds or expands`; `Tolk.Shape › shapes › broadcast_axes compares symbolic sizes` |

### tinygrad: null/test_pattern_matcher.py, test_rewrite_bottom_up_gate.py, test_graph_rewrite.py

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_simple_match | a constant pattern with a type | `O › Upat › matches a constant of a type` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_upat_any | `UPat.any` tries each alternative | `O › Upat › any matches through any of its alternatives` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_minimum_len | `allow_any_len` takes more sources, not fewer | `O › Upat › allow_any_len takes more sources, never fewer` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_match_sz_0 (skipped) | a rule with a closure | `O › Pattern_matcher › rule_ctx reads the context`: OCaml rules are closures, so tinygrad's skip reason is gone |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_match_sz_0_ctx | a rule reads a context, and an empty source list matches exactly | `O › Pattern_matcher › rule_ctx reads the context` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_uop | one operation | `O › Upat › matches an operation, and no other` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_uop_set | a set of operations | `O › Upat › matches any operation of a set` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_arg | arguments compare as numbers | `O › Upat › matches an argument as a number: 0, 0.0 and false are equal` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_filter_arg | a rule filters on its sources | `O › Upat › the sources of a rule filter it` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_dup_name | a name used twice | `O › Upat › a name used twice matches one node` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_dtype, test_dtype_set | one type, several types | `O › Upat › matches a type among several` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_src_one | ordered sources, exact count | `O › Upat › src matches the sources in order, and exactly as many` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_src_permutations | sources in any order | `O › Upat › perm matches the sources in any order` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_src_repeat | a repeated source pattern | `O › Upat › each matches every source` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_allow_len | `allow_any_len` | `O › Upat › allow_any_len takes more sources, never fewer` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_deep_src_permutations | nested permutations | `O › Upat › permutations nest` |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_src_repeat_named_first_mismatch, test_any_wildcard, test_named_any, test_empty_dtype_set, test_empty_any | a repeat whose first source does not match, alternatives one of which is a wildcard, named alternatives, no type and no alternative | `O › Pattern_matcher › a rule is given the namings of a node in the reference's order` (drawn patterns; the first, fourth and fifth are its examples) |
| tinygrad: null/test_pattern_matcher.py::TestPatternMatcher::test_global_defined_after_matcher | a compiled rule reads a global defined after its matcher | dropped: the pattern compiler is excluded (README) |
| tinygrad: null/test_graph_rewrite.py::TestBottomUpGate (2 tests) | a gate keeps the node and skips its sources | `O › Bottom_up_gate › before the sources under Fixed_point, keeps the node and leaves its sources unvisited` |
| tinygrad: null/test_graph_rewrite.py::TestModuloAndDivisionFolding::test_graph_rewrite_div_folding_bug | `full_rewrite` of a stack comparison | Codegen's section |
| tinygrad: null/test_graph_rewrite.py::TestEdgeCasesAndSpecialOperations::test_full_graph_rewrite_transcendental_edge_cases | log2 of -1 is NaN, 1/0 is +inf, folded by `full_rewrite` | Codegen's section; the values are `O › exec_alu › computes each operation as exec_alu_values.golden states › exec_alu_values.golden` (op=Ops.LOG2, op=Ops.RECIP) |
| tinygrad: null/test_graph_rewrite.py::TestGEPAndVectorizeRewrite (3 tests) | index and stack folding by `full_rewrite` | Codegen's section; the construction-time fold is `O › index › of a stack by a weak integer literal is that source, a negative one counting from the end` |
| tinygrad: null/test_graph_rewrite.py::TestBottomUpRewrite::test_const_folding | bottom-up and top-down reach the same fold with `symbolic_simple` | Symbolic's section; the law on this module's own rules is `O › Fixed_point › before and after the sources reach one fixed point on these rules` |
| tinygrad: null/test_graph_rewrite.py::TestBidirectional::test_simple, null/test_graph_rewrite.py::TestSubstitute::test_double, test_diamond | substitution everywhere | `O › substitute › replaces a node wherever it is` |
| tinygrad: null/test_graph_rewrite.py::TestSubstitute::test_double_sin_to_sqrt | the node nearest the root is replaced first | `O › substitute › replaces the node nearest the root first` |
| tinygrad: null/test_graph_rewrite.py::TestRecurse::test_no_inf_loop, test_no_inf_loop_bottom_up | a rule that returns its node declines | `O › graph_rewrite › a rule that returns its node declines, whatever the direction`; the `TrackedPatternMatcher` half is dropped: match tracking is not ported (README exclusions) |
| tinygrad: null/test_graph_rewrite.py::TestRecurse::test_inf_loop, test_inf_loop_bottom_up | a rule pair that bounces is rejected | `O › graph_rewrite › rejects rules that never settle, whatever the direction` |
| tinygrad: null/test_graph_rewrite.py::TestRecurse::test_self_referential_replacement, test_indirect_rewrite_dependency_cycle | a replacement that depends on itself is rejected | `O › graph_rewrite › rejects a replacement that depends on the node it replaces` (the message's `SIN@`/`SQRT@` labels are Python ids, not ported) |
| tinygrad: null/test_graph_rewrite.py::TestRecurse::test_self_referential_call_argument | a call whose argument is the node it replaces | `O › graph_rewrite › rejects a call whose argument depends on the call` |
| tinygrad: null/test_graph_rewrite.py::TestCallRewrite::test_wrap_node_in_call | a node becomes a call holding it, in every mode | `O › graph_rewrite › a node can become a call that holds it` |
| tinygrad: null/test_graph_rewrite.py::TestCallRewrite::test_body_shared_with_argument | a body is entered only with `enter_calls` | `O › graph_rewrite › a body is rewritten only under Enter, its arguments always` |
| tinygrad: null/test_graph_rewrite.py::TestCallRewrite::test_body_shared_with_sibling | a sibling of the body is rewritten, the body is not | `O › graph_rewrite › a body shared with a sibling is left alone, the sibling rewritten` |
| tinygrad: null/test_graph_rewrite.py::TestBidirectional::test_simple | `bpm` visits before the sources, `pm` after | `O › Around_sources › rewrites with before before the sources and with after once they are rewritten` |
| tinygrad: null/test_graph_rewrite.py::TestStopEarly::test_stop_early | `extra_pm` never enters a replacement | `O › substitute › rewrites with extra_pm too, never inside a replacement` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_topdown_simple_substitute, test_walk_topdown_rewrites_children, test_walk_topdown_diamond | a top-down walk substitutes | `O › pm_substitute › replaces each node its context maps by its image, whatever the pass and direction` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_topdown_does_not_traverse_into_replacement | top-down walk against the greedy rewrite | `O › Once › never rewrites a replacement again, whatever the direction` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_topdown_no_fixed_point | a bouncing rule applies once | `O › Once › applies a rule to a node at most once, whatever the direction`; `O › graph_rewrite › rejects rules that never settle, whatever the direction` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_topdown_children_rewritten_before_parent | sources first | `O › After_sources › rewrites the sources before the node rebuilt on them` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_topdown_self_referential_replacement | a replacement holding its node | `O › Once › accepts a replacement that holds the replaced node` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_topdown_visit_order | post-order | `O › After_sources › visits a node after its sources` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_bottomup_simple_substitute, test_walk_bottomup_does_not_traverse_into_replacement, test_walk_bottomup_unmatched_falls_through_to_children | a bottom-up walk | `O › pm_substitute › replaces each node its context maps by its image, whatever the pass and direction`; `O › Once › never rewrites a replacement again, whatever the direction` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_bottomup_parent_match_skips_children | a matched node's sources are skipped | `O › Once › leaves the sources of a node a rule before the sources replaced` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_bottomup_no_fixed_point | a bouncing rule applies once | `O › Once › applies a rule to a node at most once, whatever the direction` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_bottomup_visit_order | pre-order | `O › Before_sources › visits a node before its sources` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_bidirectional_visit_order | `bpm` pre-order, `pm` post-order | `O › Around_sources › rewrites with before before the sources and with after once they are rewritten` |
| tinygrad: null/test_graph_rewrite.py::TestWalkRewrite::test_walk_bidirectional_bpm_short_circuits | a `bpm` match skips the node's `pm` | `O › Around_sources › a match before the sources skips the node's sources and its after` |

### tinygrad: null/test_uop_repr.py, test_uop_resolve.py, test_uop_vmin_vmax.py

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_uops.py::TestUOpRepr (4 tests) | `repr` of a node, with `x0:=` sharing | `O › pp › writes each node as pretty.golden states › pretty.golden` (every node of the tests, and kernels, ranges and typed constants) |
| tinygrad: null/test_uops.py::TestUOpRepr::test_range_arg | a range's argument is its axis type, then its identity, of one part or more | `O › pp_arg › writes each argument as reprs.golden states › reprs.golden` (the `range` rows); `O › axis_id › is a range's identity`; `O › axis_type › is a range's role` |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_simple_int, test_int_add, test_rfloordiv, and the integer half of test_weak_const | `int()` of a typed, weak or summed integer | `Tolk.Shape › resolve › to_z, to_float and to_bool read a literal`; `Tolk.Shape › resolve › to_z reads a typed constant and an integer sum of constants` |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_weak_const (float half) | `float()` of a weak float | `Tolk.Shape › resolve › to_z, to_float and to_bool read a literal` |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_rtruediv, test_float_direct, test_ssimplify | float and remainder folding | Symbolic's section: without `symbolic` a float sum has no single-valued bounds |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_lt, test_leq, test_ne, test_ne_f, test_ngt | comparisons of constants | `Tolk.Shape › resolve › to_bool decides a comparison of constants` |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_ambiguous_less_than | `resolve` falls back to its default | `Tolk.Shape › resolve › resolve takes the default, true unless given, when undecided` |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_var_cmp_t, test_var_cmp_t2, test_var_cmp_f, test_var_cmp_f2, test_max | bounds decide a comparison | `Tolk.Shape › resolve › to_bool decides a comparison the bounds decide` |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_or_true, test_and_false | an absorbing boolean decides | `Tolk.Shape › resolve › to_bool decides a disjunction with true and a conjunction with false` |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_or_false, test_and_true, test_x_lt_xp1, test_var_cmp_range, test_var_cmp_assert | an undecided condition raises | `Tolk.Shape › resolve › to_bool rejects a condition with two possible values` |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_x_lt_x, test_plus_ordering_lt | `simplify` folds `x < x` and `i+j < j+i` | Symbolic's section |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_constant | a constant | `O › vmin and vmax › of a constant are the constant` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_copy | a copy and a contiguous pass bounds through | `O › vmin and vmax › of a copy and a contiguous are their source's` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_cmpne | `!=` of constants | `O › vmin and vmax › of a comparison of constants are its value` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_cmpeq | `==` of ranges that miss, touch and overlap, and of equal constants | `O › vmin and vmax › bound each operation of two intervals as binary_bounds.golden states › binary_bounds.golden` (op=Ops.CMPEQ) |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_addition_with_variable, test_vmin_vmax_subtraction_with_variable, test_vmin_vmax_multiplication_with_variable, test_vmin_vmax_with_negative_multiplication, test_vmin_vmax_with_negative_multiplication2 | interval arithmetic | `O › vmin and vmax › of a variable offset or scaled move with it`; `O › vmin and vmax › bound each operation of two intervals as binary_bounds.golden states › binary_bounds.golden` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_and_with_variable, test_vmin_vmax_and_with_negative_variable | masks, a negative one of a non-negative operand too | `O › vmin and vmax › of a mask of a variable lie within the mask`; `› of a negative mask of a non-negative operand lie within the operand`; `O › vmin and vmax › bound each operation of two intervals as binary_bounds.golden states › binary_bounds.golden` (op=Ops.AND) |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_variable_inside_special | a hardware index | `O › vmin and vmax › of a range or hardware index run from 0 to its end less 1` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_multiplication_0_inf | `0.0 * load` is unbounded, not NaN | `O › vmin and vmax › of a product with an unbounded float are infinite, never NaN` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_nested_min_max | max then min | `O › vmin and vmax › of a maximum then a minimum clamp` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_where | selections | `O › vmin and vmax › of a selection span both branches` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_shl, test_vmin_vmax_shr | shifts by a constant | `O › vmin and vmax › bound each operation of two intervals as binary_bounds.golden states › binary_bounds.golden` (op=Ops.SHL, Ops.SHR) |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_cast_unsigned, test_vmin_vmax_cast, test_vmin_vmax_cast_float_to_int, test_vmin_vmax_cast_int_to_float_grid | casts keep the part that fits, rounded | `O › vmin and vmax › bound each cast as cast_bounds.golden states › cast_bounds.golden`; `O › vmin and vmax › hold every value a cast takes`; `O › vmin and vmax › of a cast of a variable to a float, a bool or an unsigned type`; `O › vmin and vmax › of a typed integer constant outside its type are its wrapped value, a non-finite one's its type's`; `O › vmin and vmax › of a NaN constant and of invalid are their type's`; the `simplify` of `x != int(x)` is Symbolic's |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_unsigned_sub | an unsigned difference that can leave its type has its type's bounds | `O › vmin and vmax › of a committed integer that may leave its type are its type's`; `O › vmin and vmax › hold the value a committed integer wraps to` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_xor_neg1 | `x ^ -1` | `O › vmin and vmax › bound each operation of two intervals as binary_bounds.golden states › binary_bounds.golden` (op=Ops.XOR b_lo=-1) |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_xor_nonneg | an exclusive or of non-negative operands lies below the wider one's next power of two; one that may be negative is unbounded | `O › vmin and vmax › bound each operation of two intervals as binary_bounds.golden states › binary_bounds.golden` (op=Ops.XOR, a_lo and b_lo at least 0, and dtype=dtypes.uchar) |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_invalid | Invalid has no single value | `O › vmin and vmax › of a NaN constant and of invalid are their type's` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_invalid_vconst | a stack with Invalid lanes | `O › vmin and vmax › of a stack span its elements', an Invalid one 0 and 1 of an integer` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_bool_add, test_vmin_vmax_or_grid_index | a sum of booleans is their or; an or of non-negative operands lies below the wider one's next power of two, and one that may be negative is unbounded | `O › vmin and vmax › bound each operation of two intervals as binary_bounds.golden states › binary_bounds.golden` (op=Ops.ADD dtype=dtypes.bool, op=Ops.OR) |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxProperties::test_vmin_vmax_masked_read; runtime/test_uops.py::TestUOpPrograms::test_masked_read_of_bounded_param, test_masked_read_of_constant_table | a masked read of bounded storage or of a constant table may be 0 | `O › vmin and vmax › of a read at a masked coordinate take in 0`, `› of a load of a constant table are its values only where it is ungated and its coordinates valid` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxDivMod (7 tests) | division and remainder, constant and symbolic divisors, empty numerators | `O › vmin and vmax › bound each operation of two intervals as binary_bounds.golden states › binary_bounds.golden` (op=Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD); `O › vmin and vmax › of a range or hardware index run from 0 to its end less 1` (its empty range's quotient and remainder are dropped: a node that takes no value may have `vmin` above `vmax`, ops.mli `vmax`) |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxVConst (5 tests) | constant stacks of integers, floats, booleans | `O › vmin and vmax › of a stack span its elements', an Invalid one 0 and 1 of an integer` |
| tinygrad: null/test_uop_vmin_vmax.py::TestVminVmaxVConst::test_vmin_vmax_vector_with_gep | a load of an int buffer divided by 32 | `O › vmin and vmax › of a quotient of a load of an integer buffer follow its type's` |
| tinygrad: null/test_uop_vmin_vmax.py::TestConstFactor (6 tests; 1 skipped) | `const_factor` | `O › const_factor › is a known divisor`; the skipped `(x*3)*5` case is dropped: tinygrad skips it as broken |
| tinygrad: null/test_uop_vmin_vmax.py::TestDivides (5 tests; 1 skipped) | `divides` | `Tolk.Shape › divisibility › divides divides a known multiple`; the skipped `(x*6)/6` case is dropped: tinygrad skips it as broken |

### tinygrad: null/test_uops.py, test_uops_stats.py, runtime/test_uops.py

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_uops.py::TestDTypeFromUOp::test_broadcastable_promotion, test_same_dtype_fast_path | broadcastable operations promote | `O › dtype_of › derives each operation's type as dtypes_of.golden states › dtypes_of.golden`; `O › promo_dtype › is the type its nodes share, or their least upper bound` |
| tinygrad: null/test_uops.py::TestDTypeFromUOp::test_where_promotion | a selection promotes its branches | `O › dtype_of › derives each operation's type as dtypes_of.golden states › dtypes_of.golden` (op=Ops.WHERE); `O › get_idx and get_valid › split each validity as validity.golden states › validity.golden` |
| tinygrad: null/test_uops.py::TestDTypeFromUOp::test_const_dtype_from_value | a constant's type comes from its value | `O › dtype_of › is a constant's weak type of its kind, Bool for Invalid`; the tuple argument is dropped: `arg` has no tuple constant |
| tinygrad: null/test_uops.py::TestDTypeFromUOp::test_const_default_dtype_is_derived | the same under `SPEC=2` | `O › dtype_of › is a constant's weak type of its kind, Bool for Invalid`; the `SPEC=2` check is dropped: construction checks no specification (D139) |
| tinygrad: null/test_uops.py::TestDTypeFromUOp::test_invalid_dtype_and_consumers | Invalid is boolean, ignores the type, and stays last | `O › const › without a type, or of Invalid, is the weak literal of its kind`; `O › const › builds each constant as typed_constants.golden states › typed_constants.golden`; `Tolk.Shape › construction › builds each recorded graph as its golden states › stacks.golden`; `Tensor.invalids` is dropped (Tensor surface); `type_verify` is Spec's |
| tinygrad: null/test_uops.py::TestMemoryCoalescing, TestLowerIndexDtype (3 tests) | coalescing, `pm_lower_weak` | Codegen's section and Uop_weak's section |
| tinygrad: null/test_uops.py::TestSafeCast (3 tests) | `simplify` removes casts | Symbolic's section |
| tinygrad: null/test_uops.py::TestSafeCast::test_const_float_to_int, test_const_float_to_int_wraps | a float constant cast to an integer: NaN is 0, an infinity the type's least or greatest, 1.9 is 1, and a finite value past the type wraps | `D › Data types › const › is each constant of each data type as its golden states › const.golden` (every integer type at `nan`, `inf`, `-inf`, `1.5`, `70000.0`, `1e39`) |
| tinygrad: null/test_uops.py::TestSafeCast::test_const_nan_to_int_tensor | a NaN tensor cast to int32 reads 0 | dropped: a device run; the constant's value is the row above's |
| tinygrad: null/test_uops.py::TestConstFloatEq::test_nan_eq_ne_agree, test_invalid_eq_defers_to_reflected | Python's `==`/`!=` protocol on constants | dropped: constants compare with `Dtype.equal_const`, which Dtype's section tests |
| tinygrad: null/test_uops.py::TestConstFloatEq::test_matchers_agree_on_nan | a NaN argument matches a NaN constant | `O › Upat › a NaN argument matches a NaN constant`; the compiled matcher is dropped (the pattern compiler is not ported) |
| tinygrad: null/test_uops.py::TestExecALU::test_sqrt | sqrt of 0 | `O › exec_alu › sqrt of zero is zero` |
| tinygrad: null/test_uops.py::TestExecALU::test_trunc_nonfinite, test_trunc_neg_zero, test_invalid_poison, test_div, test_truncdiv, test_mod, test_recip, test_bool_cmplt, test_bool_cmpne, test_bool_where, test_overflow | `exec_alu` values, truncation, Invalid | `O › exec_alu › computes each operation as exec_alu_values.golden states › exec_alu_values.golden` (every operand of these tests is a row); `O › exec_alu › Invalid poisons every binary operation` |
| tinygrad: null/test_uops.py::TestExecALU::test_int_pow | integer powers wrap at their type; an integer to a negative power is 0 but for 1 and -1 | `O › exec_alu › an integer power wraps at its type, and a negative power truncates toward 0`; `O › exec_alu › computes each operation as exec_alu_values.golden states › exec_alu_values.golden` (the weak integer rows) |
| tinygrad: null/test_uops.py::TestGatedStoreRewrite (5 tests), TestFastIdiv (13 tests) | gated stores, fast division | Codegen's section |
| tinygrad: null/test_uops.py::TestUOpMethod::test_compare_alu_same_src_different_arg (skipped) | nodes are ordered by `<` | dropped: tinygrad skips it; `O › compare › is a total order that agrees with equal` |
| tinygrad: null/test_uops.py::TestUOpMethod::test_uop_variables | a `Tensor` program's variables | dropped: Tensor surface; `Tolk.Shape › variables › variables are the variables u reads, each once, sorted by name` |
| tinygrad: null/test_uops.py::TestUOpMethod::test_const_factor | `const_factor` of a hardware index | `O › const_factor › is a known divisor` |
| tinygrad: null/test_uops.py::TestUOpMethod::test_variable_no_buffer_identity | a variable, bound or not, is no buffer | `O › has_buffer_identity › is true of storage through reshapes and, if asked, an After` |
| tinygrad: null/test_uops.py::TestUOpMethod::test_cmp_self_folding_multidim | `simplify` folds `x < x` | Symbolic's section |
| tinygrad: null/test_uops.py::TestUOpMethod::test_cmpeq_canonical | equality is CMPEQ of type bool, an inequality and a logical not its equality to False, and simplify folds a double negation and `x == True` | `O › lt, gt, le, ge, eq and ne › build each comparison as comparisons.golden states › comparisons.golden`, `bitwise.golden`; `Tolk.Shape › symbolic_simple › identities › x = true, x <> false, a double negation, where x true false and an idempotent operation of x with itself are x` |
| tinygrad: null/test_uops.py::TestUOpMethod::test_replace | `replace` changes a field, and rejects an unknown one | `O › replace › is the node itself when nothing changes`; the unknown field is dropped: labelled arguments make it a type error |
| tinygrad: null/test_uops.py::TestUOpMethod::test_const_zero_neg_zero_different | 0.0 and -0.0 are different nodes | `O › Identity › constants of other bits or kinds are different nodes` |
| tinygrad: null/test_uops.py::TestUOpMethod::test_const_nan_same | two `float('nan')` constants are one node | `O › Identity › a NaN constant is one node with its own bits`; NaNs of different bits are not: `O › Identity › constants of other bits or kinds are different nodes` (D27) |
| tinygrad: null/test_uops.py::TestUOpStr (3 tests) | `str` is compact and `eval` reads it back | Render's section; `eval` is dropped (Python source) |
| tinygrad: null/test_uops.py::TestUPatHelpers::test_location | a pattern records its source location | dropped: `UPat.location` serves match statistics, not ported (README exclusions) |
| tinygrad: null/test_uops.py::TestUopsObject::test_nested | the device of a 10k-deep graph | `O › device › of a deep graph needs no deep recursion` |
| tinygrad: null/test_uops.py::TestUOpRender (7 tests) | `render` | Render's section |
| tinygrad: null/test_uops.py::TestContiguousViewOffset (9 tests) | `contiguous_view_offset` | `Tolk.Prepare › contiguous_view ›` "storage is its own view from 0" (`test_simple`), "a shrink of leading rows starts at their first element" (`test_shrink`), "an element is a view at its offset" (`test_shrink_to_one`), "bytes of one whole element are a view of the storage" (`test_bitcast_shrink_to_one`), "an expand repeats" (`test_expand_is_none`), "an expanded constant is no view" (`test_expand_const_is_none`), "a pad adds elements" (`test_shrink_invalid`), "a shrink of inner columns skips elements" (`test_strided`); `test_2d` by the law `contiguous_view › shrinks and permutes are found exactly when they are a run`; `contiguous_view` is Prepare's (D4) |
| tinygrad: null/test_uops.py::TestBitcastBufferView, TestLocalAccess, TestAssembly (every test but the two below) | renderer output | the renderers' sections |
| tinygrad: null/test_uops.py::TestAssembly::test_int_compare_without_negation | a negated comparison of an int32 or uint32 with a constant is one comparison, and a comparison between two neighbours an equality | `DO › late_patterns › rewrite each graph as its golden states › late_comparison_cmplt.golden`, `late_extremes_cmplt.golden`; `DO › late_patterns › a negated uint8 comparison keeps its value at every uint8` |
| tinygrad: null/test_uops.py::TestAssembly::test_use_cmpne | an inequality of a uint32 load and 7 renders as one CMPNE, without CMPEQ | `DO › late_patterns › rewrite each graph as its golden states › late_comparison_cmpne.golden` (`x != y`, `u != 7`), whose renderer lists CMPNE |
| tinygrad: null/test_uops.py::TestAssembly::test_signed_compare_moves_negation | `-x < 7` and `-x < -y` of int32 loads lose their negations | D24: only where no negation wraps, `S › sym › values › keeps an integer graph's value at its width, wrapping included` (row `a negation crosses a comparison only where it does not wrap`); tolk keeps the loads' negations, as their bounds reach the type's least value |
| tinygrad: null/test_uops_stats.py (all) | kernel cost estimates | Renderer's section (`Estimates.from_uops`) and the engine's (`estimate_uop`) |
| tinygrad: runtime/test_uops.py::TestFloatUOps, TestNonFloatUOps, TestBoolUOps | a device computes each operation as Python does | the Python side is `O › exec_alu › computes each operation as exec_alu_values.golden states › exec_alu_values.golden`; the device side is an Exec test of the renderer layers |
| tinygrad: runtime/test_uops.py::TestBitcastBufferView, TestLocalAccess, TestZeroRange, TestUOpPrograms | kernels run on a device | Exec tests of the renderer layers |

### L2: null/test_tensor_uop_mixin.py, test_tensor_uop_representation.py

A `Tensor` and a UOp built by the same calls must be the same node. tolk
has no `Tensor`, so each kept method's UOp graph is a golden instead.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpBinop::test_mul_float_int, test_mul_bool_int | mixed types promote with a cast | `O › Elementwise › a binary operation promotes its operands to their least upper type`; `UOp.arange` is dropped (not kept) |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpBinop::test_add_scalar_float_on_int | a float literal on an int | `O › add › promotes its operands, a weak constant staying weak, as weak_promotion.golden states › weak_promotion.golden` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpBinop::test_div_tensor_by_tensor, test_div_int_by_int, test_div_broadcast_tensor_by_tensor | true division | `O › div, mod_ and fmod › build each quotient and remainder as division.golden states › division.golden`; `O › div, mod_ and fmod › build each quotient and remainder by a constant as constant_division.golden states › constant_division.golden` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpBinop::test_div_sum_by_sum, test_isclose | `sum`, `isclose` | dropped: not kept |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpBinop::test_floordiv_int, test_floordiv_float, test_rfloordiv_int, test_mod_int, test_mod_float, test_div_trunc_int, test_div_trunc_float, test_fmod_int, test_fmod_float, test_floordiv_bool, test_mod_bool, test_fmod_bool | rounding divisions by type | `O › div, mod_ and fmod › build each quotient and remainder by a constant as constant_division.golden states › constant_division.golden` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpClone::test_clone | `clone` | `Tolk.Shape › storage › builds each recorded graph as its golden states › clones.golden` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpClone::test_clone_deviceless_const | a clone of a constant goes to the default device | dropped: there is no default device (RFC 0010 Law 9); `Tolk.Shape › storage › a clone of a weak value commits its type` |
| tinygrad: null/test_edgecases.py::TestInputValidation::test_repeat_negative | a negative repeat is refused | `Tolk.Shape › movement › repeat raises for a negative repeat` |
| tinygrad: runtime/test_ops.py::TestOps::test_squeeze (a sequence of axes) | `squeeze` of several axes | dropped: `Shape.squeeze` takes one axis or all, which rune's lowering uses; several are one reshape |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpGradient | `gradient` | dropped: rune owns differentiation |
| tinygrad: runtime/test_flip.py::TestFlip::test_symbolic_zero_and_singleton | a flip of an axis of every size from 0, the size a variable's | `Tolk.Shape › movement › flip reverses each axis it names and keeps the others` (sizes from 0, one to three axes, flipped in either order), `› flip reverses a view of variable size at each size` (0 to 4); the kernels are Rangeify's `variable_staged`, `variable_flipped_store` |
| tinygrad: runtime/test_flip.py::TestFlip::test_gradient, test_symbolic_gradient, test_partial_store_gradient | the gradient of a flip, its arithmetic and traffic linear in the size | dropped: rune owns differentiation; the kernel a flip compiles to is Codegen's `flip_<target>.golden` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpGetitem (all) | `__getitem__` | dropped: not ported (README exclusions) |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpCumalu, TestTensorUOpCumMinMax, TestTensorUOpArgMinMax, TestTensorUOpSequential, TestTensorUOpOneHot, TestTensorUOpSort, TestTensorUOpAllclose, TestTensorUOpRand, TestTensorUOpGather, TestTensorUOpInterpolate, TestTensorUOpLoss, TestTensorUOpScatter, TestTensorUOpScatterReduce, TestTensorUOpMaskedSelect, TestTensorUOpNonzero, TestTensorUOpPool, TestTensorUOpConv2d, TestTensorUOpHashing, TestTensorUOpEinsum, TestTensorUOpSoftmax, TestTensorUOpQR, TestTensorUOpSVD | the other `Tensor` methods | dropped: not kept; rune's lowering |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpCast::test_cast_str_dtype, null/test_tensor_uop_mixin.py::TestTensorUOpBitcast::test_bitcast_str_dtype | a type named by a string | dropped: types are `Dtype.t` values; reading a name is `Dtype.of_string` (Dtype's section) |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpBitcast::test_bitcast_same_dtype | a bitcast to the same type is the node | `O › cast › to the node's own type is the node`; `O › bitcast › to the node's own type is the node` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpBitcast::test_bitcast_same_and_diff_size | bitcasts that keep, widen or narrow the element | `O › bitcast › builds each bitcast as bitcasts.golden states › bitcasts.golden`; `Tolk.Shape › shapes › a bitcast scales its last axis by the ratio of item sizes`, `Tolk.Shape › shapes › a bitcast rejects a last axis the ratio does not divide` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpCat (4 tests) | `cat` along each axis, three inputs, a negative axis | `Tolk.Shape › movement › builds each recorded graph as its golden states › concatenation.golden` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpPad::test_pad_flat, test_pad_flat_negative, test_pad_grouped_none | constant padding, negative, `None` axes | `Tolk.Shape › movement › builds each recorded graph as its golden states › padding.golden` (the flat spelling is `Tensor` syntax; the interface takes one pair per axis) |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpPad::test_pad_circular, test_pad_circular_zero_after, test_pad_reflect, test_pad_reflect_negative, test_pad_replicate, test_pad_replicate_negative | other padding modes | dropped: only constant padding is kept |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpStack::test_stack_dim0, test_stack_dim1, test_stack_3tensors, test_stack_new_last, test_stack_mixed_dtype | `stack` | `Tolk.Shape › construction › builds each recorded graph as its golden states › stacks.golden` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpStack::test_stack_index_dtype | a stack of weak constants | `O › bitcast › builds each bitcast as bitcasts.golden states › bitcasts.golden` (its last node) |
| tinygrad: null/test_tensor_uop_mixin.py::TestUOpEmpty::test_empty_dtype_string | a type named by a string | dropped: types are values |
| tinygrad: null/test_tensor_uop_mixin.py::TestUOpEmpty::test_empty_like_dtype_override | `empty_like` with a type is storage | `Tolk.Shape › storage › builds each recorded graph as its golden states › clones.golden`; `Tolk.Shape › storage › empty_like on another device takes u's shape` |
| tinygrad: null/test_tensor_uop_mixin.py::TestUOpEmpty::test_empty_like_sharded_to_single_device | a sharded value's `empty_like` on one device | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: null/test_tensor_uop_mixin.py::TestUOpEmpty::test_empty_direct_singleton_tuple_device | a one-device tuple canonicalizes | dropped: canonicalizing devices is Device's (L6) |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpCreation::test_empty, test_empty_like | `empty`, `empty_like` | `Tolk.Shape › storage › builds each recorded graph as its golden states › clones.golden` |
| tinygrad: null/test_tensor_uop_mixin.py::TestTensorUOpCreation::test_full, test_full_kwargs, test_full_symbolic_fill, test_zeros, test_ones, test_invalids, test_arange, test_arange_empty, test_arange_step, test_linspace, test_linspace_one_step, test_eye, test_eye_rect, test_triu, test_triu_diagonal, test_tril, test_tril_diagonal | other creation methods | dropped: not kept |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_uop_scalar_const_lifts_kind | a scalar constant takes the kind of the other operand's type and stays weak, its value converted to that kind; a bare weak constant node and the scalar build one node | `O › Elementwise › a weak constant takes the other operand's kind and stays weak`; `O › add › promotes its operands, a weak constant staying weak, as weak_promotion.golden states › weak_promotion.golden` (`a + 1`, `a + 1.5`, `x + 2`); `O › const › without a type, or of Invalid, is the weak literal of its kind` |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_weak_int_binop (the dtype lines) | shifts and bitwise operations of weak and committed integers keep the left operand's type, and floats are refused | `O › dtype_of › derives each operation's type as dtypes_of.golden states › dtypes_of.golden` (op=Ops.SHL, Ops.SHR, Ops.AND, Ops.OR, Ops.XOR) |

## Spec

The suite is `Tolk.Spec` (`uop/spec/`), written `S` below.
`verdicts.golden` gives, for 261 nodes, the verdict of each of the five
specifications (`True`, `False`, or `None` when no rule decides); its test is
`S › Specifications › each judges each recorded node as its golden states › verdicts.golden › case=<case>`. `bounds.golden` gives the shared
verdict of 48 accesses with `CHECK_OOB` off and on, and `failures.golden`
the message of `type_verify` under `tensor`, `program`, and `tensor` without
entering calls. Each table's nodes are the sources of the sink of its
`_nodes.golden`, in row order.

tinygrad hands the accesses its bounds do not prove to z3, which tolk
does not have (README exclusions); the generator stands in a z3 that cannot
decide, so each `checked` verdict is tinygrad's under the rule that an
unproved access fails.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `uop/spec.py` spec_shared, spec_tensor, spec_program, spec_full (without spec_hcq, see the README), spec_kernel_graph (no test file targets the rules) | each rule's verdict on nodes it accepts, rejects and declines | `S › Specifications › each judges each recorded node as its golden states › verdicts.golden` (every row) |
| tinygrad: `null/test_dtype_weak.py::TestWeakPromotion` and `null/test_renderer_failures.py::TestCStyleFailures`, as 239268dfb and 877687166 changed them | a store's value has its target's type, a weak operand matches only its own kind, a reshape's shape is integers | `S › Specifications › each judges each recorded node as its golden states › verdicts.golden › case=a store of int32 into float32`, `a store of a weak float into float32`, `a store of a weak integer into float32`, `a sum of int32 and a weak float`, `a where over float32 and a weak integer`, `a stack of float32 and a weak integer`, `a cmplt of int32 and a weak float`, `a reshape by a float shape` |
| tinygrad: `uop/spec.py` type_verify | the message `UOp verification failed at {i} on {op} {dtype} {n} {srcs} {arg}`, the position in toposort order, `enter_calls` | `S › type_verify › fails on each recorded graph with the message its golden states › failures.golden`; `S › type_verify › fails at the first node, sources first, that the specification does not accept` |
| tinygrad: `uop/spec.py` type_verify (`DEBUG >= 3`) | the graph's listing prints before the failure | `S › type_verify › a failure first prints the graph's nodes when DEBUG is 3 or more, as its golden states › debug_listing.golden`; `S › type_verify › prints nothing when DEBUG is below 3` |
| tinygrad: `uop/spec.py` validate_index | with `CHECK_OOB`, vmin and vmax prove an access; multi-index accesses and the invalid index skip the check | `S › shared › with check_oob, accepts each recorded access as its golden states › bounds.golden` (a shrink's run is checked within its storage; a shrink of several axes by its bounds over all axes, which pass `a load of a two-axis shrink past its columns`); `S › shared › without check_oob, accepts each recorded access as its golden states › bounds.golden`; `S › shared › with check_oob, an access through an index passes iff the bounds of its index lie within the storage`; `S › shared › without check_oob, every access through an index passes` |
| tinygrad: `uop/spec.py` validate_index (z3 on the gate) | a gate or a mask proves an access | dropped: z3 is excluded (README); pinned the other way by `S › shared › with check_oob, a gate never changes whether an access passes` |
| tinygrad: `uop/ops.py` UOpMetaClass.__call__ (`SPEC > 1`) | a created node is checked against spec_full, with `CHECK_OOB` off | `S › construction › builds a node that breaks the full specification, whatever SPEC`; `S › Specifications` pins `Spec.full` |
| tinygrad: `uop/ops.py` UOpMetaClass.__call__ (`SPEC <= 1`, cache hit) | no check below 2; a cached node returns before the check | `S › construction › builds a node that breaks the full specification, whatever SPEC` |
| tinygrad: `uop/ops.py` UOpMetaClass.__call__ (`SPEC > 2`) | the shape of each created node is computed | dropped: construction computes no shape (D139) |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_weak_int_binop (the `type_verify([bad], spec_shared)` lines) | bitwise operations on float32 and weak floats fail the shared spec | `S › Specifications › each judges each recorded node as its golden states › verdicts.golden` (an and of float32, an and of weak floats); `type_verify`'s list form is dropped: every tinygrad caller passes a graph, and a one-node list is the node's graph with sources that pass |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_weak_int_binop (the dtype lines) | shift and bitwise data types | Ops' section (`dtype_of`) |
| tinygrad: null/test_uops.py::TestDTypeFromUOp::test_invalid_dtype_and_consumers (the `type_verify(u, spec_shared)` loop) | Invalid matches any type in a stack, a sum, a where, both sides of a comparison, an index | `S › Specifications › each judges each recorded node as its golden states › verdicts.golden` (a stack of float32 and the invalid constant, a sum of float32 and the invalid constant, a where over float32 and the invalid constant, a cmplt of the invalid constant and float32, a cmplt of float32 and the invalid constant, an index by the invalid constant) |
| tinygrad: null/test_uops.py::TestDTypeFromUOp::test_const_default_dtype_is_derived (`SPEC=2`) | constants build under the construction check | dropped: construction checks no specification (D139); the data types are Ops' section |
| tinygrad: null/test_uops.py::TestUPatHelpers::test_location | spec_shared's first pattern is located in spec.py | dropped: pattern locations are match tracking (README exclusions) |
| tinygrad: null/test_uop_symbolic.py::TestMoveWhereOnLoad::test_bool_index_preserves_dtype | the rewrite's output passes spec_shared | `Tolk.Symbolic › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestMoveWhereOnLoad test=test_bool_index_preserves_dtype` |
| tinygrad: null/test_validate_oob.py::TestValidateOOB::test_const_index | constant indexes 0, 15, 16, 42 into 16 elements | `S › shared › with check_oob, accepts each recorded access as its golden states › bounds.golden` (a load at the first element, … at the last element, … one past the last element, … far past the last element) |
| tinygrad: null/test_validate_oob.py::TestValidateOOB::test_unnamed_param_slots_are_independent | two unnamed scalar parameters in other slots are distinct, so their difference reaches below 0 | `S › shared › with check_oob, accepts each recorded access as its golden states › bounds.golden` (a load at a difference of two parameters) |
| tinygrad: null/test_validate_oob.py::TestValidateOOB::test_shrink_access | runs of 4 that a range moves 4 apart, within 16 elements and past 15 | `S › shared › with check_oob, accepts each recorded access as its golden states › bounds.golden` (a load of runs a range moves within the buffer, … past the last element); `S › shared › with check_oob, an access through a shrink passes iff its run lies within the storage` |
| tinygrad: null/test_validate_oob.py::TestValidateOOB::test_variable_index | variables over 0..15, 0..20, -5..10 | `S › shared › with check_oob, accepts each recorded access as its golden states › bounds.golden` (a load over the elements, … past the last element, … before the first element) |
| tinygrad: null/test_validate_oob.py::TestValidateOOB::test_range_with_mask, test_variable_with_mask, test_gated_store, test_or_in_mask, test_xor_in_mask, test_float_cast_in_mask, test_bool_cast_in_mask, test_load_as_index, test_load_bool_as_mask, test_gated_local | a mask proves an access in bounds | `S › shared › with check_oob, accepts each recorded access as its golden states › bounds.golden` (a load over a guarded range, … a guarded variable, a store over a guarded variable, a load from a local buffer within its end: all fail, as z3 cannot decide); the rest dropped: z3 is excluded (README) |
| tinygrad: null/test_validate_oob.py::TestValidateOOB::test_floordiv, test_mod, test_shr, test_and, test_max | vmin and vmax of floor division, modulo, shifts, masks and maximum prove an access | `S › shared › with check_oob, accepts each recorded access as its golden states › bounds.golden` (a load over half a longer range, … modulo the length, … modulo more than the length, … masked to the length, … shifted into the buffer, … shifted past the buffer, … a clamped variable, … a variable clamped too little) |
| tinygrad: null/test_validate_oob.py::TestValidateOOB::test_shl, test_or, test_or_negative, test_float_cast_in_index, test_bitcast_in_index, test_load_from_shrink_as_index | bounds that z3 proves beyond vmin and vmax | dropped: z3 is excluded (README); the bounds these nodes have are Ops' section |
| tinygrad: null/test_validate_oob.py::TestValidateOOB::test_wrapping_int_in_index | an index whose cast or sum wraps | `S › shared › with check_oob, accepts each recorded access as its golden states › bounds.golden` (a load at a cast that wraps into the buffer, … at a cast that wraps before the first element, … past the last element where an unsigned sum wraps); z3 proves the first within the buffer, which the bounds alone refuse |
| tinygrad: null/test_validate_oob.py::TestShiftBounds (7 tests) | `validate_index_with_z3` | dropped: z3 is excluded (README) |
| tinygrad: runtime/test_tensor_variable.py::TestTensorVariable (`CHECK_OOB`) | a shrink by a variable past its dimension fails at realize | dropped: needs the schedule and the runtime (L6, L9) |
| tinygrad: null/test_const_folding.py, null/test_graph_rewrite.py, null/test_simplify_valid_idx.py, runtime/test_arange.py, runtime/test_linalg.py, runtime/test_tensor_cores.py, runtime/test_wait_loop.py, runtime/test_uops.py | set `SPEC` or `CHECK_OOB` for their own tests | dropped: they test other modules under a setting |

## Transcendental

Outcomes are tests of the suite `Tolk.Transcendental`. The graph goldens
pin every operation, constant and data type of each function for Float32 and
Float64, and of the reductions and `xpow` for Float16 too, and `values.golden`
and `pow_values.golden` pin the value of tinygrad's graphs, evaluated node by
node, at about 260 inputs per function and type: special values, the
reductions' boundaries and values drawn from their bits. `accuracy.golden`
holds each function within one ulp of its correctly rounded result, mpmath's,
at about 400 inputs per function and type, in every float from Float16 up.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `null/test_transcendental.py::TestTranscendentalFunctions::test_payne_hanek_reduction` | `(r, q)` of `12π + 0.1`, `12π`, `12π - 0.1` | payne_hanek_reduction › removes quarter turns from 12 pi and its neighbours (the three inputs); payne_hanek_reduction › builds the graph its golden states › `payne_hanek_*.golden` |
| tinygrad: `null/test_transcendental.py::TestTranscendentalFunctions::test_cody_waite_reduction` | `(r, q)` of `12π + 0.1` | cody_waite_reduction › removes quarter turns from 12 pi + 0.1; cody_waite_reduction › builds the graph its golden states › `cody_waite_*.golden` |
| tinygrad: `null/test_transcendental.py::TestTranscendentalFunctions::test_frexp` | mantissa and exponent of ±1, ±2, 5, 1000 in Float64, the sign dropped | frexp › frexp v is (m, e), \|v\| = \|m\| * 2^e and 0.5 <= \|m\| < 1, m signed as v but in Float64 (these values its examples); frexp › builds the graph its golden states › `frexp_*.golden` |
| tinygrad: `null/test_transcendental.py::TestTranscendentalFunctions::test_rintk` | rounding of 0, ±5, ±5.5, ±5.999 | rintk › rintk d is d plus a half of its sign, rounded in d's type, truncated (these values its examples); rintk › rintk gives the signed integer of its float's width |
| tinygrad: `null/test_transcendental.py::TestTranscendentalFunctions::test_pow2if` | `2^q` for q in ±{0, 1, 2, 10, 63} | pow2if › pow2if q is 2^q at every normal exponent; pow2if › pow2if gives the float it names; pow2if › builds the graph its golden states › `pow2if_*.golden` |
| tinygrad: `null/test_transcendental.py::TestTranscendentalSchedule` (3 tests) | sin, log2 and exp2 of sums fuse into one kernel under `TRANSCENDENTAL=2` | dropped: fusion is the scheduler's, its suite (L6); the rewrite the setting forces is patterns › rewrite each graph as its golden states › `patterns_all_forced_float.golden` |
| tinygrad: `runtime/test_transcendental.py::TestTranscendentalMath::test_float64`, `test_float32`, `test_float16` | exp, log and sin agree with numpy within atol/rtol 3e-2/1e-5, 2e-5/1e-5 and 1e-2/5e-3 (sin of Float64 below 1e8) | accuracy › exp2, log2 and sin are within an ulp of the values their golden states › `accuracy.golden`, xsin ~fast below 30 (on exp2 and log2: `Tensor.exp` and `Tensor.log` scale them in the frontend, nx); functions › compute each value their golden states › `values.golden` |
| tinygrad: `runtime/test_transcendental.py::TestTranscendentalMath::test_exp_near_inf` | exp just below overflow is finite | functions › compute each value their golden states › `values.golden` (xexp2 at 1023.9, 127.9, 15.9, 22.9 and the thresholds); xexp2 › xexp2 of a float32 is inf from 128 and 0 below -149 |
| tinygrad: `runtime/test_transcendental.py::TestFromFuzzer::test_sin` | sin at ±25, ±35, 30, 0, π/2 within 1 ulp of 1.0, 2π within 1.5 | accuracy › exp2, log2 and sin are within an ulp of the values their golden states › `accuracy.golden`, whose sin rows they are |
| tinygrad: `runtime/test_transcendental.py::TestFromFuzzer::test_log2` | log2 of ±tiny × {1, 1e10, 1e20, 1e30}, 0 and 9e-7 within 1 ulp of 1.0 | accuracy › exp2, log2 and sin are within an ulp of the values their golden states › `accuracy.golden`, whose log2 rows they are |
| tinygrad: `runtime/test_transcendental.py::TestFloat16Log2::test_float16_log2_basic` | Float16 log2 of 1 to 1000 | accuracy › exp2, log2 and sin are within an ulp of the values their golden states › `accuracy.golden`, its half log2 rows |
| tinygrad: `runtime/test_transcendental.py::TestFloat16Log2::test_float16_log2_special` | Float16 log2 of inf, 0, -1, NaN | special values › log2 is IEEE's at the infinities, NaN, zeros, 1, 2, 0.5 and below 0, its half rows |
| tinygrad: `runtime/test_transcendental.py::TestTranscendentalMath::test_log2_special_values` | Float16 and Float32 log2 of ±0, ±inf, ±NaN and ±1 under `TRANSCENDENTAL=2` | special values › log2 is IEEE's at the infinities, NaN, zeros, 1, 2, 0.5 and below 0, its rows of each type |
| tinygrad: `runtime/test_transcendental.py::TestFloat16Log2::test_float16_log2_denormal` | Float16 log2 of 1e-4, 6e-5, 1e-5 | accuracy › exp2, log2 and sin are within an ulp of the values their golden states › `accuracy.golden`, whose half log2 rows draw its subnormals |
| tinygrad: `runtime/test_transcendental.py::TestTranscendentalVectorized::test_exp2_vectorized`, `test_log2_vectorized`, `test_sin_vectorized` | the functions on vectors of widths 1 to 128 | dropped: vector widths are the devectorizer's and the executor's (L4, L7); the scalar values are `values.golden` and the accuracy properties |
| tinygrad: `runtime/test_transcendental.py::TestTranscendentalVectorized::test_pow_vectorized` | pow of (0.001, 200) to (-10, 10) | xpow › its four tests; xpow › computes each power its golden states › `pow_values.golden`; vectors dropped as above |
| tinygrad: `runtime/test_ops.py::TestOps::test_pow_int_dtypes` | integer powers on a device: products that wrap, negative exponents, exponents past their type's bounds, constant bases | xpow_int › a power wraps as repeated products do (every committed integer type drawn, exponents past the width and negative ones drawn); an exponent past its type's bounds is not drawn: a committed integer's bounds stay within its type (D24), so `xpow_int`'s case for one reads the type's bounds only as tinygrad's does; `Codegen › an integer power is the repeated product at its type`; a constant base is `Symbolic › powers › c ** x stays a power for an integer x` |
| tinygrad: `runtime/test_transcendental.py::TestTranscendentalVectorized::test_sqrt_vectorized` | sqrt of (0, 100) | patterns › rewrite each graph as its golden states › `patterns_*.golden`, where SQRT is `xpow d 0.5`; vectors dropped as above |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU` (the unary tests of bfloat16 and the 8-bit floats) | exp2, log2, sin and sqrt of the narrow floats on a device | patterns › on a narrow float, an operation is its float32 function at the widened value, rounded once; patterns › rewrite each graph as its golden states › `patterns_none_{bfloat16,fp8e4m3,fp8e5m2fnuz}.golden`; the device run is the executor's (L7) |
| tinygrad: `null/test_graph_rewrite.py::TestEdgeCasesAndSpecialOperations::test_full_graph_rewrite_transcendental_edge_cases` | `log2(-1)` folds to NaN | dropped: constant folding is Symbolic's, its suite; the decomposition's value is special values › log2 is IEEE's at the infinities, NaN, zeros, 1, 2, 0.5 and below 0, its -1 rows |
| tinygrad: `null/test_dtype_weak.py::TestWeakPromotion::test_weak_transcendentals` | `Tensor.exp` of a Python number is weak | dropped: the frontend's promotion (nx), and `Uop.Ops`' data types |
| tinygrad: `transcendental.py` `get_transcendental_patterns` (no test) | which operations are rewritten, the Float32 detour of the narrow floats, SQRT to `xpow` | patterns › rewrite each graph as its golden states › `patterns_*.golden` (none, all, all forced, exp2+log2, sqrt of bfloat16); patterns › a target with every operation keeps the graph; patterns › a target without the operations is left none of them |
| tinygrad: `transcendental.py` asserts `d.dtype in TRANSCENDENTAL_DTYPES`, dictionary lookups (no test) | a function of the wrong type fails | errors › `<function>` refuses a node of another type, Float16 included for the functions; errors › pow2if refuses an integer of another width; xpow › xpow takes the other floats |
| tinygrad: `transcendental.py` `exponent_bias` (no test) | the bias of each float, fnuz one more | exponent_bias › is the bias its golden states › `exponent_biases.golden` |
| tinygrad: `transcendental.py` `shl`, `shr` (no test) | multiplication and floor division by `2^n` | shl › shl x n is x * 2^n, an integer's wrapped at its width; shr › shr x n is x // 2^n, the divisor read in x's type and a float's quotient rounded before the floor; shl › shl raises on a negative count; shr › shr raises on a negative count; shl › builds the graphs its golden states, with shr's › `shifts.golden` |

## Tc

Outcomes are tests of the suite `Tolk.Tc`. `tensor_cores.golden` holds a
row per core of every target list, with its `repr`, types, fragments, `dims`,
`threads`, `axis_coords`, `base_upcast_axes` and both relabellings, and
`frag_coords.golden` the coordinates of each operand. tinygrad's tests of
tensor cores all apply the TC optimisation, render or run a kernel; the tables
they read are these goldens.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `runtime/test_tensor_cores.py::TestTensorCores` (23 tests: `test_tensor_cores`, `_nan`, `_emulated_half`, `_partial_sum_in_accumulator`, `_extra_locals`, `_upcast_shared_axis`, `_padto_warp`, `_group_reduce`, `_failed_padto`, `_nested_reduce`, `_contracted_m`, `_codegen`, `_padded`, `_padded_uops`, `_padto_unroll`, `_padto_masked_operand`, `_multi_reduce`, `_unroll_phi`, `_unroll_casted_phi`, `_unroll_casted_phi_with_children`, `test_tc_shape_padded`, `test_tc_padto_full_upcast`) | the TC optimisation, its padding and its WMMA on each renderer's cores | dropped: `Codegen.Opt.Postrange` (L4), the renderers (L5) and the executor (L7); the types and fragments they read are `targets › a target lists its cores in order, as their golden rows state`, and their `dims` `dims › is the tile its golden row states` |
| tinygrad: `runtime/test_tensor_cores.py::TestTensorCores::test_tensor_cores_fp8_signed` | each 8-bit float core multiplies signed values | dropped: a run on the device's tensor cores (the executor, L7); the cores, RDNA 4's among them, are `tensor_cores.golden`'s and `targets › amd_rdna4 has two cores of 8-bit floats into floats`; a run on `gfx1201` hardware is pending |
| tinygrad: `null/test_custom_kernel.py::TestCustomKernel::test_loop_acc_gemm_tc_refused` | a serial loop refuses the TC optimisation | dropped: `Codegen.Opt.Postrange` (L4) |
| tinygrad: `renderer/tc.py` `pm_validate_wmma_rdna3`, `pm_validate_wmma_rdna4`, `pm_validate_wmma_cdna` (no test) | bit reinterpretations of WMMA operands for the LLVM AMD renderer | dropped: excluded with their only reader, `renderer/llvmir.py` (README exclusions) |
| tinygrad: `renderer/tc.py` `TensorCore.__post_init__` (no test) | the fragments a core refuses | `v › accepts and refuses fragments as its golden states › refused.golden` (17 cases, accepted and refused) |
| tinygrad: `renderer/tc.py` `get_cuda`, `get_amd` (no test) | the cores of an architecture | `cuda › gives an architecture's cores as its golden states`, `amd › gives an architecture's cores as its golden states` |
| tinygrad: `renderer/tc.py` dataclass `repr` | a core prints as its fields | `pp › prints a core as its golden row states` |

## Opt

The suite is `Tolk.Opt` (`codegen/opt/opt/`), written `P` below.

tinygrad orders two optimisations as the tuples `(op, axis, arg)`, and cannot
compare two splits of one axis and amount into different targets, a host
accident recorded in the README's CPython rows: `comparisons.golden` leaves
those pairs out, and `P › compare › is a total order` covers them. A split that is not from
the top is `(amount, target)` in tinygrad whether or not it spells the
`False`; the heuristic never spells it, and tolk prints it the same way.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `codegen/opt/__init__.py` (no test file targets it) | `Opt.__repr__` | `P › pp › formats an optimisation as reprs.golden states` (every row, the splits not from the top among them); `P › pp › formats a split's target as opt.mli states, AxisType and its name` |
| tinygrad: `codegen/opt/__init__.py` (no test file targets it) | the axis an optimisation acts on | `P › axis is the axis an optimisation acts on` (every row) |
| tinygrad: `codegen/opt/__init__.py` (no test file targets it) | `dataclass(order=True)` and `OptOps.__lt__` | `P › compare › orders optimisations as comparisons.golden states` (every row); `P › compare › is a total order`; `P › equal holds exactly of the same optimisations`; `P › compare › orders splits otherwise equal by target: global, local, upcast` |
| tinygrad: `codegen/opt/__init__.py` (no test file targets it) | `check` and `KernelOptError` | Postrange's section: a refusal is `Scheduler.apply_opt`'s `Error`, and `apply_opts` raises it as `Invalid_argument`, so `Opt` holds the types alone |
| tinygrad: `runtime/test_kernel_opts.py`, `runtime/test_linearizer.py`, `null/test_linearizer.py`, `runtime/test_opt_gemm.py`, `runtime/test_tensor_cores.py`, `null/test_uops.py`, `null/test_uops_stats.py`, `null/test_gen_float4.py`, `runtime/test_custom_kernel.py`, `null/test_custom_kernel.py` | optimisations applied to kernels, and the `KernelOptError` of those that do not apply | Postrange's section: `apply_opt` makes the checks and returns a refusal as an `Error` |

## Uop_weak

The suite is `Tolk.Uop_weak` (`uop/uop_weak/`), written `W` below. A golden
check is named after its golden, which holds a graph and its rewrite by one
pass.

| Source | Behaviour | Outcome |
|---|---|---|
| DIVERGENCES D44 | an integer cast of a weak expression computes in integers, a 64-bit unsigned one included | `W › pm_commit_weak › a 64-bit unsigned cast of a weak expression keeps its value past a float's precision`, `W › pm_commit_weak › computes an integer cast in integers` |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_weak_expression_anchors_at_strong_lub | a cast commits a mixed expression at the cast's width, whatever the default float | `W › pm_commit_weak › rewrites each graph as its golden states › cast_anchors_a_mixed_expression_at_the_cast.golden`; the `Tensor` half is dropped: `Tensor` surface, the frontend is nx |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_cast_weak_expression_commits_at_cast_floor | a cast below the default float never narrows | `W › pm_commit_weak › rewrites each graph as its golden states › cast_never_narrows_below_the_default_float.golden` |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_store_weak_value_uses_destination_dtype | a store commits a weak value at its destination's type | `W › pm_commit_weak › rewrites each graph as its golden states › store_commits_its_value_at_the_destination.golden` |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_weak_srcs_commit_only_at_a_concrete_lub | weak sources stay weak without a committed peer; a where's weak arm stays bare | `W › pm_commit_weak › rewrites each graph as its golden states › weak_sources_stay_weak_without_a_committed_peer.golden`; `W › pm_commit_weak › rewrites each graph as its golden states › where_keeps_a_weak_arm_bare.golden` |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_derivable_const_rounds_at_the_derived_width | a derivable literal is rounded to its peer's width, in place | `W › pm_commit_weak › rewrites each graph as its golden states › peer_rounds_a_derivable_literal.golden`; the folds `x * 1` and `x * -1` that follow are `Tolk.Symbolic › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestWeakPromotion test=test_derivable_const_rounds_at_the_derived_width` |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_weak_shift_lhs_commits_the_node | a shift commits its weak operand, and so the node | `W › pm_commit_weak › rewrites each graph as its golden states › shift_commits_its_weak_operand.golden` |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_committed_const_conversion_folds | `symbolic_simple` folds a cast of a committed constant | `Tolk.Symbolic › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestWeakPromotion test=test_committed_const_conversion_folds` |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_uop_scalar_const_lifts_kind, test_weak_int_binop, test_float_unary_on_weakint_stays_weak | how arithmetic on nodes promotes weak constants, and the specification of weak bitwise operations | dropped here: Ops' section (`test_uop_scalar_const_lifts_kind` and the dtype lines of `test_weak_int_binop`), Spec's (L1, its `type_verify` lines) and Dtype's (`test_float_unary_on_weakint_stays_weak`) |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_rand_requires_concrete, test_reduce_strips_weakness, test_broadcasted_keeps_const_weak, test_div_sub_operand_kept_weak, test_changed_rows, test_unchanged_rows, test_dot_defers_weak, test_weak_transcendentals | the data types of `Tensor` operations | dropped: `Tensor` surface, the frontend is nx; rune's lowering maps nx's types |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_null_lowering, test_computed_float_index_lowers | a realized program stores no weak type | dropped: realizing a `Tensor` on a device, the engine's (L7) |
| tinygrad: null/test_dtype_weak.py::TestWeakStorageBoundary::test_weak_has_no_storage | a `Tensor` of a weak type has no storage | dropped: `Tensor` surface; `Shape.param` and `Ops.new_buffer` refuse weak types in `Ops`' section |
| tinygrad: null/test_dtype_weak.py::TestNoRedundantWide (2 tests) | a kernel computes in 64 bits only where its bounds need it | dropped: the whole codegen pipeline (`full_rewrite`), Codegen's section (L4) |
| tinygrad: runtime/test_dtype_weak.py (every test) | weak `Tensor` values realized on a device: defaults, stacked and truncating weak casts, bounds through movements, storage | dropped: realizing `Tensor`s on a device, the engine's (L7) and rune's lowering; the conversions they check are `W › pm_lower_weak › rewrites each graph as its golden states › lower_stacked_weak_casts_as_two_conversions.golden`, `W › pm_lower_weak › rewrites each graph as its golden states › lower_a_weak_int_cast_of_a_float_as_a_conversion.golden` and `W › pm_lower_weak › keeps the value of each integer node it rewrites` |
| tinygrad: null/test_uops.py::TestLowerIndexDtype::test_gated_shrink_lowers_to_selected_width | a gated shrink lowers to the width its bounds need, and no weak width is left but a literal's | `W › pm_lower_weak › rewrites each graph as its golden states › lower_a_gated_shrink_to_the_width_its_bounds_need.golden`; `W › pm_lower_weak › leaves no weak width but a literal's` |
| tinygrad: null/test_uops.py::TestLowerIndexDtype::test_reg_buffer_size_lowers | a register buffer's size stays a bare literal, the only weak width left | `W › pm_lower_weak › rewrites each graph as its golden states › lower_keeps_a_register_buffer_size_bare.golden` |
| tinygrad: null/test_simplify_valid_idx.py::TestImageSimplification::test_drop_gate_committed_in_the_index_pass | committing inside the index pass leaves the gate's copy of an expression shared | dropped: runs with `indexing_simplify` on image loads, Codegen's section (L4) |

## Movement

The suite is the group `mop_cleanup` of `Tolk.Shape` (`uop/shape/`, after tinygrad's
`uop/movement.py`), written `M` below. A
golden check is named after its golden, which holds a graph and its cleanup. A
test of offsets that are nodes simplifies them with Symbolic's rules.

tinygrad tests `mop_cleanup` only through the passes that include it
(`symbolic_simple`, `earliest_rewrites`, the codegen pipeline and the jit's
input capture); those tests belong to their passes' sections.

## Divandmod

The suite is the group `div_and_mod_symbolic` of `Tolk.Shape` (`uop/shape/`, after
tinygrad's `uop/divandmod.py`), written `DM` below.
Each golden holds divisions and remainders, each followed by its rewrite by
`div_and_mod_symbolic` applied once, or by itself where no rule applies. A
golden named after a claim holds one case, built in the suite. Its goldens sit in
`uop/shape/divandmod/`, so a golden check is named `divandmod/<name>.golden`. A golden
`test_<name>.golden` holds every division and remainder of the tinygrad test of
that name, which `gen/uop/shape/divandmod.py` records while the test runs.

tinygrad's symbolic tests assert what the whole rule set makes of an
expression (`sym`, `simplify`): those claims are Symbolic's section. Here each
division and remainder they build is rewritten by this matcher alone.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_uop_symbolic.py (every test that builds a division or a remainder, one golden each: TestSymbolic, TestSymbolicNumeric, TestSymInfer, TestSymbolicRealWorld, TestFuzzFailure, TestInvalidIndex, TestGatedUopGivenValid, TestRangeSplitting) | the rewrite of each division and remainder the test builds | `DM › rewrites each recorded division as its golden states › divandmod/test_<name>.golden`; `DM › keeps the value of each recorded division` |
| tinygrad: null/test_uop_symbolic.py::TestSymbolic::test_div_mod_zero | a division or remainder by 0 raises | `DM › raises Division_by_zero for a divisor that is always 0` (6 rows) |
| tinygrad: null/test_uop_symbolic.py::TestSymbolic::test_variable_divmod | a variable bounded by another | dropped: a variable's bounds are values (`Ops.variable`), so `gen/uop/shape/divandmod.py` records no division that reads a variable bounded by a node |
| tinygrad: null/test_uop_symbolic.py (the tests that build no division or remainder) | the other symbolic rules | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=<Class> test=<test>` (Symbolic's section) |
| tinygrad: null/test_uop_symbolic.py::TestFuzzFailure (11 tests) | simplifying an expression keeps its value | `DM › rewrites each recorded division as its golden states › divandmod/test_fuzz_failure<n>.golden` (test_fuzz_failure1 is test_uop_symbolic.py's too); `DM › keeps the value of each recorded division`; the claim on the whole rule set is `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestFuzzFailure test=test_fuzz_failure<n>` |
| tinygrad: null/test_simplify_valid_idx.py (44 tests) | valid and index simplification | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestValidIdxSimplification test=<test>` (Symbolic's section); the image tests and `indexing_simplify` are dropped there |

## Render

A test that renders after simplifying does so with Symbolic's rules.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `null/test_uops.py::TestUOpRender::test_render_ssimplified_marg_outside_toposort` | a movement's size, simplified to a node the graph never held, is still written, and a range whose bound is ordered after it is its name | `Tolk.Render › render › after simplifying › writes each expression as its golden states › symbolic_rendered.golden › case=shrink_of_simplified_offset`, `case=range_after_shrink` |
| tinygrad: `null/test_uops.py::TestUOpRender::test_render_vectorize_empty`, `test_render_vectorize_same`, `test_render_vectorize_different` | a stack is its sources between braces, `{}` when empty | `Tolk.Render › render › writes each expression as its golden states › expressions_rendered.golden › case=stack_empty`, `case=stack_same`, `case=stack_different` |
| tinygrad: `null/test_uops.py::TestUOpRender::test_render_vectorize_empty_simplified`, `test_render_vectorize_same_simplified`, `test_render_vectorize_different_simplified` | the same after simplifying | `Tolk.Render › render › after simplifying › writes each expression as its golden states › expressions_rendered.golden` (the `simplified` column) |
| tinygrad: `null/test_helpers.py::TestProd::test_variable`, `test_variable_order` | the product of a variable and integers writes as `(a*12)`, whatever the order | `Tolk.Render › render › after simplifying › writes each expression as its golden states › symbolic_rendered.golden › case=product_of_variable`, `case=product_of_variable_last`; the product itself belongs to `Shape` (`Sint.prod`) |
| tinygrad: `null/test_helpers.py::TestCeilDiv::test_symbolic`, `test_symbolic_negative_offset` | `ceildiv` of a node writes as `((v+5)//6)` | dropped: `ceildiv` on nodes has no reader among the ported files; `Helpers.ceildiv` is on integers |
| tinygrad: `null/test_uop_symbolic.py` (`helper_test_variable` and the eight `.render()` asserts), `null/test_simplify_valid_idx.py` (the `.render()` asserts) | a rewrite gives the expected expression | dropped here: they test the symbolic rules, with `render` as the printer: `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=<Class> test=<test>` |
| tinygrad: `null/test_uop_graph.py` (`print(sink.render())`) | none, a debug print | dropped: no claim |
| tinygrad: `null/test_viz.py` (`ret.render()` in `rewrite_group` names) | none about `render` | dropped: viz is excluded |
| tinygrad: `null/test_viz.py::TestViz::test_index_label_large_src` | a graph node's label renders an access's indices alone | dropped: viz is excluded; the indices' brackets are `render`'s, pinned by its goldens' accesses |
| tinygrad: `null/test_viz.py::TestVizIntegration::test_estimates`, `null/test_viz.py::TestCLI::test_deep_input_ast` | viz's profile of estimates, and its listing of a deep graph | dropped: viz is excluded |
| tinygrad: `null/test_uops.py`, `null/test_encodings.py`, `null/test_renderer_failures.py` (`renderer.render(uops)`) | a device renderer's source | dropped here: those are `Renderer.render`, not `uop/render.py`; each belongs to its renderer's section |
| tinygrad: `uop/render.py` `renderer` (no test file covers every rule) | every rule: storage, externals, ranges, loops, constants, casts of constants, casts, the unary and ternary forms, movements, the twelve infix operations and their precedence, indices, stages, loads, stacks, and the repr of any other node | `Tolk.Render › render › writes each expression as its golden states › expressions_rendered.golden` (145 cases), `› writes any other node as Ops.pp prints it › unrendered_rendered.golden`; `› writes a tree of the infix operations over variables and integers that reads back as that tree` and `› … with no parentheses but those precedence needs, a comparison's, its operands' and the whole's` (the parenthesis laws) |
| tinygrad: `uop/uir.py` `render_uir`, `_render_arg`, `_val`, `_fields_str`, `uops_colors` | a node a line, constants and stacks of constants written in their users, each kind of argument and value, a root without a line, the operation's colour | `Tolk.Uir › render › writes each graph as its golden states › program_uir.golden`, `program_uir_colored.golden`, `args_uir.golden`, `store_kernel_uir.golden`, `symbolic_vars_uir.golden`, `roots_uir.golden`; `› writes a constant in its user`, `› writes a line per node that is no constant nor stack of constants, numbered from 0, and one for a root without one`, `› writes a root with a line as render_nodes writes its graph`, `› writes without colour without color, whatever no_color`; `Tolk.Uir › render_nodes › writes nothing for no node`, `› raises Not_found on a source with a line that is not among the nodes` |
| tinygrad: `null/test_uir_render.py::TestSSARender::test_symbolic_variable` | | `Tolk.Uir › render › writes each graph as its golden states › symbolic_vars_uir.golden` |
| tinygrad: `null/test_uir_render.py::TestSSARender::test_args`, `test_quoted_args` | an inline root, an argument equal to its defaults, estimates holding nodes, strings that are no word | `Tolk.Uir › render › writes each graph as its golden states › roots_uir.golden`, `args_uir.golden` |
| tinygrad: `null/test_uir_render.py::TestParseUIR::test_format` | a kernel's exact text, and that text read back | the text: `Tolk.Uir › render › writes each graph as its golden states › store_kernel_uir.golden`; the reading: dropped, `parse_uir` is excluded (README Exclusions) |
| tinygrad: `null/test_uir_render.py::TestSSARender::test_gemm_pre_rangeify`, `test_conv_kernel_graph`, `test_conv_noopt`, `test_gemm_kernel_graph`, `test_const_typing`, `test_where_max_bool`, `test_complex_programs`, `test_bound_variable`, `test_buffer_in_call_body`, `test_program`, `test_nan_pattern`; `null/test_uir_render.py::TestParseUIR::test_studentgrad_syntax`, `test_errors` | text read back as the graph it writes | dropped: `parse_uir` is excluded (README Exclusions); what is written for each kind of node and argument is `args_uir.golden`'s |
| tinygrad: `null/test_uir_render.py::TestSSARender::test_template_param`, `test_multi_device`, `test_amd_instructions` | templates, several devices, AMD instructions read back | dropped: `parse_uir` is excluded, and so are several devices and the ISA path (README Exclusions); templates (`UOp.template`) are not ported |
| tinygrad: `uop/render.py` `pretty_print` | a node's repr | dropped here: `Ops.pp`, in `Ops`' suite |
| tinygrad: `uop/render.py` `renderer_infer` | Python source | dropped: excluded (README Exclusions) |

## Renderer

The suite is `Tolk.Renderer` (`renderer/renderer/`), written `R` below.
`kernels.golden` holds the kernels of `null/test_uops_stats.py`, linearized as
`to_program` linearizes them, and `estimates.golden` what `Estimates.from_uops`
gives for each, with and without `ignore_indexing`; `symbolic_kernels.golden`
and `symbolic_estimates.golden` hold kernels over a variable and their
estimates at three of its values. `<case>_program.golden` holds programs that
`to_program` compiles for Clang and Metal, with the empty compiler so that no
toolchain shapes them, and `layouts.golden` where `TinyELF.iter_sig` packs each
of their signatures.

A kernel's trip counts are typed constants, casts of literals, which the
symbolic rules fold. The tests tagged `assert-compile` run in
a second process with `ASSERT_COMPILE=1`, since a process reads the variable
once; the default process runs with `ASSERT_COMPILE=0`.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `null/test_uops_stats.py::TestMemoryCount::test_add`, `test_add_const`, `test_expanded`, `test_self_add`, `test_self_add_transposed`, `test_self_add_assign` | `mem` counts each buffer once, a broadcast read at its own size | `R › Estimates.of_uops › estimates each recorded kernel as its golden states › estimates.golden › case=add_uint8`, `add_const_uint8`, `add_expanded_uint8`, `self_add_uint8`, `self_add_transposed_uint8`, `self_add_assign_uint8` |
| tinygrad: `null/test_uops_stats.py::TestMemoryCount::test_add_slice` | none | dropped: skipped in tinygrad ("depends on subbuffer working", "no longer supported") |
| tinygrad: `null/test_uops_stats.py::TestMemoryCount::test_copyout` | a copy's estimate | dropped: `estimate_uop` of a copy is `codegen/hcq2.py`'s (L7), not `from_uops` |
| tinygrad: `null/test_uops_stats.py::TestUOpsStatsMatmulHalf` (3 tests) | `GlobalCounters.global_ops` of emulated tensor-core matmuls | dropped: counters of a run on the PYTHON device, the executor's (L7); the count of a tensor core product is `R › Estimates.of_uops › counts a tensor core product as 2NMK shared among its threads` and `estimates.golden › case=gemm_tc_half` |
| tinygrad: `null/test_uops_stats.py::TestUOpsStats::test_triangular_loop_estimate` | a range whose end reads an outer range counts its greatest trips: 3 * 3 stores of 4 bytes | `R › Estimates.of_uops › counts a range bounded by another range at its greatest trips` (the estimate is the renderer-independent `from_uops`) |
| tinygrad: `null/test_uops_stats.py::TestUOpsStats::test_isa_store_estimate` | a store of one int32 counts 4 bytes in `lds` and `mem` | `R › Estimates.of_uops › counts the bytes a store writes` (its estimate is `from_uops` before instruction selection) |
| tinygrad: `null/test_uops_stats.py::TestUOpsStats::test_simple_add`, `test_simple_add_sq`, `test_cat_equal_pieces`, `test_simple_matmul`, `test_simple_matmul_8192` | `ops` and `mem` of elementwise, concatenation and matmul kernels | `R › Estimates.of_uops › estimates each recorded kernel as its golden states › estimates.golden › case=simple_add`, `simple_add_sq`, `cat_equal_pieces`, `cat_unequal_pieces`, `simple_matmul`, `simple_matmul_8192` |
| tinygrad: `null/test_uops_stats.py::TestUOpsStats::test_mulacc` | a `MULACC` has the stats of a `MUL` and an `ADD` | `R › Estimates.of_uops › counts a multiply-add as a multiply and an add` |
| tinygrad: `null/test_uops_stats.py::TestStatsOptimized::test_gemm`, `test_gemm_one_upcasted`, `test_gemm_upcasted`, `test_gemm_upcasted_locals`, `test_gemm_group`, `test_reduce` | `ops`, `mem` and `lds` of a 64x64 gemm under optimisations, and of a sum | `R › Estimates.of_uops › estimates each recorded kernel as its golden states › estimates.golden › case=gemm`, `gemm_one_upcasted`, `gemm_upcasted`, `gemm_upcasted_locals`, `gemm_group`, `reduce` (the kernels with locals on CUDA) |
| tinygrad: `null/test_uops_stats.py::TestStatsOptimized::test_gemm_tc_unroll`, `test_gemm_tc_unroll_half` | a tensor-core gemm | `R › Estimates.of_uops › estimates each recorded kernel as its golden states › estimates.golden › case=gemm_tc_half`; the float gemm refuses the TC optimisation on sm_80 without TF32 and tinygrad skips it, and the half one is skipped in tinygrad |
| tinygrad: `null/test_device.py::TestCompiler::test_compile_cached` | a miss compiles and fills the disk cache | `R › Compiler.compile_cached › compiles a source once and keeps its binary` |
| tinygrad: `null/test_device.py::TestCompiler::test_compile_cached_disabled` | with `CCACHE=0` nothing is cached | `R › Compiler.compile_cached › compiles every time with ccache off` |
| tinygrad: `null/test_device.py::TestCompiler::test_device_compile` | a device compiles with `CCACHE=0` | dropped: realizes on a device, the executor's (L7) |
| tinygrad: `device/metal/test_metal.py`, `device/amd/test_llvm.py` (`CompileError`) | a toolchain rejects bad source | dropped here: the Metal and AMD compilers' sections (L5, L7); `R › Compiler.compile › raises what the toolchain rejects` pins the propagation |
| tinygrad: `null/test_device.py::TestCompiler::test_compile_cached` | a hit does not compile | `R › Compiler.compile_cached › returns the binary the table holds` |
| tinygrad: `null/*`, `runtime/*` (28 files: `supported_dtypes()` in skip conditions) | none | dropped: skip conditions, no claim |
| tinygrad: `renderer/__init__.py` `Renderer.supported_dtypes` (no test) | every data type, without double when long is emulated | `R › supported_dtypes › is the data types its golden states for each emulated setting › supported_dtypes.golden` (7 settings: none, `long`, `int64`, `double`, `half,long`, `ulong`, `,long,`); `keeps only native data types, in order`; `keeps double when the target lacks long natively`; `rejects an emulated name that is no data type` |
| tinygrad: `renderer/__init__.py` `with_storage` (no test; used by `codegen/__init__.py`'s bool storage) | an access restated at another type retypes its storage, or the bitcast view it reaches | `R › with_storage › restates each recorded access as its golden states › restated.golden` (10 accesses: of a parameter, gated, loaded, after a store, of a buffer, of local and register storage, at its own type, of a bitcast view, of external storage); laws over parameters, buffers, allocations, external storage, REFPARAMs and bitcast views, each covered: retypes the storage and every node on the way, keeping their other sources; identity at the storage's type; round trip; `raises Invalid_argument where the first sources reach no storage or a constant table` |
| tinygrad: `renderer/__init__.py` `TinyELF.iter_sig` (read by `codegen/__init__.py` `pack_args`, ops_cpu, hcq2) | values packed from an offset, each aligned to its size | `R › Tiny_elf.iter_sig › packs each program's signature from each offset as its golden states › layouts.golden` (offsets 0, 3 and 8); `R › Tiny_elf.layout › packs a compiled program's parameters as iter_sig packs its signature`; `packs each value at the next offset aligned to its size` |
| tinygrad: `renderer/__init__.py` `TinyELF.from_program` (read by ops_cl, ops_metal, ops_nv, ops_qcom, realize) | a compiled program as its binary, name and signature, in slot order | dropped: the engine reads a program's binary and name from the program itself (README exclusions); the signature the goldens pack is `R › Tiny_elf.layout`'s, and the order of a program's parameters is `Tolk.Shape › programs › kernel_params is every parameter in slot order, buffers and scalars` |
| tinygrad: `renderer/__init__.py` `Estimates.__add__`, `simplify`, and `from_uops` branches with no test (loops, `SPECIAL`, registers, the `END` gate of `ignore_indexing`) | the arithmetic of estimates, and each rule of the count | `R › Estimates.zero`; `R › Estimates.add` (each count the exact sum, past `max_int` too; symbolic counts); `R › Estimates.simplify` (an integer for constants, value kept); `R › Estimates.of_uops` (one test per rule) |
| tinygrad: `renderer/__init__.py` `Renderer` class attributes, `render`, `Compiler()` | the base renderer's defaults | `R › v › defaults describe a target that renders nothing` (every field, `render`, `native` and the compiler among them), `keeps the fields it is given` |
| tinygrad: `renderer/__init__.py` `Compiler.compile_cached` `ASSERT_COMPILE` (no test) | a miss is refused under `ASSERT_COMPILE` | `R › Compiler.compile_cached` (4 tests tagged `assert-compile`: refuses to compile, naming the source; refuses without a cachekey; returns a binary the table holds; refuses a held binary while the disk cache is disabled), `R › Compiler.compile › compiles under ASSERT_COMPILE`, `R › Compiler.compile_all › refuses under ASSERT_COMPILE, naming the first source missing`; the default process's `compile_cached` tests compile with `ASSERT_COMPILE=0` |
| tinygrad: `renderer/__init__.py` `Renderer.asm`, `__reduce__`, `Compiler.server`, `compile_server` | assembly, pickling, a compile server | dropped: the ISA path is excluded, OCaml does not pickle, and compilation workers are domains (D5) |

## Decomp_op

The suite is `Tolk.Decomp_op` (`codegen/decomp/decomp_op/`), written `DO`
below. A graph golden holds the sink of its inputs and that sink rewritten to a
fixed point by one matcher alone. `fast_idiv_grid.golden` holds tinygrad's
`fast_idiv` of every integer type over 13 bounds and 28 divisors (the uint64
edges, 2^64 and 2^70 + 1 included), with and without a wider type, and the
laws check every quotient against `Bigint.div` in the interpreter.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `null/test_uops.py::TestFastIdiv::test_division_power_of_two` | TRUNCDIV of int32 and uint32 by 2 becomes SHR | `DO › late_patterns › rewrite each graph as its golden states › late_cdiv_shr.golden` (uint by 8, int by 8 of a dividend of each sign); `DO › late_patterns › truncating divisions and remainders keep their values` |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_floormod_power_of_two` | MOD by 8 becomes AND, no TRUNCMOD | `DO › simplifying_patterns › rewrite each graph as its golden states › simplifying_floormod_shr_and.golden` (`m % 4`, `k % 8`, `w % 2^63`) |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_max_keeps_bound_for_idiv` | MAX survives the simplifying patterns, so `(max(x,0)+1)//3` needs no sign correction | `DO › simplifying_patterns › rewrite each graph as its golden states › simplifying_floordiv_*.golden` (the last division); MAX's late lowering is `DO › late_patterns › rewrite each graph as its golden states › late_max_cmplt.golden` |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_floordiv_power_of_two` | DIV by 2 of each 32 and 64-bit type becomes SHR, no TRUNCDIV or TRUNCMOD | `DO › simplifying_patterns › rewrite each graph as its golden states › simplifying_floordiv_shr_and.golden` (`m // 8`, `w // 2^63`); `DO › simplifying_patterns › floor divisions and remainders keep their values` |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_unsigned_floordiv_is_cdiv` | unsigned DIV and MOD have no sign correction | `DO › simplifying_patterns › rewrite each graph as its golden states › simplifying_floordiv_*.golden`, `simplifying_floormod_*.golden` (`w // 2^63`, `w % 2^63` by a typed constant) |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_fast_idiv_and_mod` | uint32 TRUNCDIV and TRUNCMOD by 3 become SHR | `DO › late_patterns › rewrite each graph as its golden states › late_cdiv_shr_fast_idiv.golden` (`x` in [0, 2^32 - 1] by 7); `DO › fast_idiv › renders each quotient as its golden states › fast_idiv_grid.golden` |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_fast_idiv_nonpositive_divisor` | no SHR for a divisor of -3 or 0 | `DO › fast_idiv › fast_idiv declines a divisor that is not positive`; `late_cdiv_shr_fast_idiv.golden` (`p` by -3, `p` mod 0) |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_fast_idiv_cmod_kept_when_idiv_declines` | TRUNCMOD by a variable, and uint64 TRUNCMOD by 3, stay TRUNCMOD | `DO › late_patterns › rewrite each graph as its golden states › late_cdiv_shr_fast_idiv.golden` (`p` mod `d`, `w` mod 3) |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_fast_idiv_bounded_numerator_zero` | `x` in [0, 1] divided by 3 is 0 | `DO › fast_idiv › builds each quotient its golden states › fast_idiv_folds_a_small_dividend.golden`; `DO › fast_idiv › fast_idiv of a dividend below the divisor is zero of its type` |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_fast_idiv_remove_powers_of_two` | `r // 448` for `r` below 2^20 shifts out 64 first and stays in int32 | `DO › fast_idiv › builds each quotient its golden states › fast_idiv_shifts_out_powers_of_two.golden` |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_fast_idiv_overflow` | (expected failure) uint32 by 7 over the whole range | `DO › fast_idiv › renders each quotient as its golden states › fast_idiv_grid.golden` (u32 4294967295 by 7 is `None` without a wider type, and widens to u64 with one) |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_disable_fast_idiv` | with `DISABLE_FAST_IDIV`, TRUNCDIV by 3 stays | `DO › late_patterns › rewrite each graph as its golden states › late_cdiv_shr.golden` (`~disable_fast_idiv:true`) |
| tinygrad: `null/test_uops.py::TestAssembly::test_mulacc_shl` | `a*4096 + b` becomes MULACC after SHL | `DO › late_patterns › rewrite each graph as its golden states › late_mulacc_mulacc_shl.golden` |
| tinygrad: `null/test_uops.py::TestAssembly::test_use_cmpeq` | `(x != 7) != True` becomes CMPEQ | `DO › late_patterns › rewrite each graph as its golden states › late_comparison_cmpeq.golden` |
| tinygrad: `external/fuzz_fast_idiv.py` | z3 proves the rewrite equals truncating division for random types, bounds and divisors | `DO › fast_idiv › fast_idiv x d is x / d wherever it applies` (500 cases); `DO › fast_idiv › fast_idiv is division on the grid's dividends` |
| tinygrad: `null/test_const_folding.py::TestThreefryConstFolding::test_threefry` | THREEFRY of constants, decomposed, folds to a constant | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestThreefryConstFolding test=test_threefry` (the fold of the decomposed hash to the hash's value, D13); `DO › threefry2x32 › the hash of constants simplifies to a constant`; `DO › threefry2x32 › the hash of constants folds to its value` |
| tinygrad: `runtime/test_randomness.py::TestRandomness::test_threefry_against_reference_full`, `test_threefry_tensors_cnt` and the other `Tensor.rand` tests | seeds, counters and floats of `Tensor.rand` | dropped: the frontend's random numbers are nx's `Rng`; the hash itself is `DO › threefry2x32` |
| tinygrad: `null/test_tensor_uop_mixin.py::test_threefry`, `test_threefry_random_bits` | `Tensor.threefry` is `UOp.threefry` | dropped: the `Tensor` surface (README exclusions) |
| tinygrad: `codegen/decomp/op.py` `threefry2x32` (no test) | the graph of the hash | `DO › threefry2x32 › builds the graph its golden states › threefry.golden`; `DO › threefry2x32 › Random123's known answers` (Random123's three `threefry2x32_20` vectors) |
| tinygrad: `codegen/decomp/op.py` `get_simplifying_rewrite_patterns` (no test) | each rule with and without SHR, AND and THREEFRY | `DO › simplifying_patterns › rewrite each graph as its golden states › simplifying_{floordiv,floormod,threefry}_{none,shr_and,shr_and_threefry}.golden`; `DO › simplifying_patterns › a target with Threefry keeps it` |
| tinygrad: null/test_uops.py::TestNegLowering::test_int_neg | a product by -1 at its type lowers to a negation, unsigned included | `DO › late_patterns › rewrite each graph as its golden states › late_negation_neg.golden` (`u * -1` at uint32) |
| tinygrad: `codegen/decomp/op.py` `get_late_rewrite_patterns` (no test) | each rule with and without its operations | `DO › late_patterns › rewrite each graph as its golden states › late_<family>_<ops>.golden` (max, logical, mul, cdiv, negation, comparison, extremes, mulacc, division); `DO › late_patterns › the late rules keep the values of integer expressions` |
| tinygrad: `codegen/decomp/op.py` power-of-two rules, `fast_idiv` and the one-integer-between rule on `True`, a float or `Invalid` (no test) | CPython's `TypeError`s and `True == 1` (README, CPython rows) | `DO › simplifying_patterns › a remainder by True is no mask`, `› a division by 2.0 is no shift`; `DO › late_patterns › a product by 2.0 is no shift`, `› a truncating division by 2.0 is no shift`, `› fast_idiv's rule declines a divisor that is no integer`, `› the one-integer-between rule declines Invalid` |

## Decomp_dtype

The suite is `Tolk.Decomp_dtype` (`codegen/decomp/decomp_dtype/`),
written `DD` below. A golden `<type>_<kernel>.golden` holds the kernel that
tinygrad's CPU pipeline hands to its "decomp dtypes" pass for a `Tensor`
program, with `<type>` emulated, and what the pass makes of it. For the narrow
floats, tinygrad's `f2f` is held as a placeholder, which the
suite replaces with `Decomp_dtype`'s conversions (D9). A cast to a narrow float
from a type more precise than a float32, an emulated 64-bit integer among them
(D9's), has no golden: its value laws pin it. Each golden is
checked on a target that lacks the type. The check on a target told to emulate
it covers one kernel of each type and the kernels of several; every kernel that
computes outside a narrow float runs emulated against native, at drawn storage.
The value laws compare emulated kernels with `Dtype.truncate` and the codecs, at
every float32 exponent's rounding cases and every 8-bit code, and at drawn
values.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `runtime/test_dtype.py::TestEmulatedHalf`, `TestEmulatedBFloat16Type`, `TestEmulatedFp8e4m3`, `TestEmulatedFp8e5m2` (the `TestDType` cases, emulated) | casts to and from each type, its bit reinterpretations and its arithmetic, on data without subnormals, within a tolerance that allows flushing | `DD › pm_dtype_decomps › narrow floats › *` for every narrow float: casts from float32, doubles, 8 to 64-bit integers and the other narrow floats; casts to float32; bit reinterpretations; each exact, subnormals included (D9); `DD › pm_dtype_decomps › rewrites each kernel as its golden states, f2f's conversions in place › <type>_*.golden` and `DD › pm_dtype_decomps › each golden's kernel writes, emulated, what it writes natively` |
| tinygrad: `runtime/test_dtype.py::TestEmulatedInt64DType`, `TestEmulatedUInt64DType`, with `runtime/test_dtype.py::TestInt64DType::test_int64_to_uint32_to_int64`, `runtime/test_dtype.py::TestUint64DType::test_uint64_load`, `test_uint64_cast_double` | 64-bit casts, loads and bit reinterpretations through 32-bit words | `DD › pm_dtype_decomps › 64-bit integers › an emulated cast from {int32,uint32,int8,bool} wraps it`, `› an emulated cast to {int32,int8,uint16,the other 64-bit integer} wraps it`, `› an emulated bit reinterpretation as the other 64-bit integer wraps it`, `› an emulated cast from a float32 rounds towards zero`, `› an emulated cast from a float16 rounds towards zero`, `› an emulated cast to a float32 is the nearest`, `› an emulated cast to a double is the nearest`, `› an emulated 64-bit integer cast to a narrow float rounds once`; `DD › pm_dtype_decomps › rewrites each kernel as its golden states, f2f's conversions in place › {i64,u64}_*.golden` |
| tinygrad: `runtime/test_dtype.py::TestInt64DType::test_float_cast_int64`, `runtime/test_dtype.py::TestUint64DType::test_float_cast_uint64`, `test_uint64_cast_float_rounds_once`, `test_uint64_cast_double_rounds_once`, run emulated; `runtime/test_dtype_alu.py::TestDTypeALU::test_emulated_cast_float` | casts between floats and emulated 64-bit integers | `DD › pm_dtype_decomps › 64-bit integers › an emulated cast from a float32 rounds towards zero`, `› an emulated cast to a float32 is the nearest`, `› an emulated cast to a double is the nearest`, their values among the examples; `DD › pm_dtype_decomps › rewrites each kernel as its golden states, f2f's conversions in place › {i64,u64}_{from_float,from_half,to_float,to_double}.golden` |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_emulated_mulacc` | an emulated 64-bit multiply-add | `DD › pm_dtype_decomps › 64-bit integers › an emulated multiply-add is exact, wrapped` |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_emulated_float16`, `test_emulated_bfloat16`, `test_emulated_fp8e4m3`, `test_fp8e5m2`, `test_fp8e4m3fnuz`, `test_fp8e5m2fnuz` | binary operations of the emulated type against numpy, within a tolerance for flushed subnormals | `DD › pm_dtype_decomps › narrow floats › emulated arithmetic computes in float32 and rounds once, at the store` (add, sub, mul, max, exact); `› an emulated comparison of narrow floats compares their values`; `› an emulated selection keeps every code, a signalling NaN's included` |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_emulated_*_unary` (float types) | exp2, log2, sqrt, sin and the others on an emulated type | `DD › pm_dtype_decomps › rewrites each kernel as its golden states, f2f's conversions in place › <type>_exp2.golden`, `<type>_sqrt.golden` (the operand widened, the result narrowed); the functions themselves are `Transcendental`'s |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_emulated_int64`, `test_emulated_uint64`, `test_emulated_int64_unary`, `test_emulated_uint64_unary` | integer binary and unary operations of emulated 64-bit integers | `DD › pm_dtype_decomps › 64-bit integers › an emulated {add,sub,mul,and,or,xor,max,truncating division,truncating remainder,cmplt,cmpeq,cmpne,negation,selection} ...`, each drawing int64 and uint64 (edges of the type included) |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_emulated_shl`, `test_emulated_shr` | shifts of int64 and uint64 by 0, 5, 31, 32 and 62 or 63 | `DD › pm_dtype_decomps › 64-bit integers › an emulated shl shifts left by a count below 64`, `› an emulated shr shifts right by a count below 64` (tinygrad's values as examples, then drawn counts below 64) |
| tinygrad: `runtime/test_tensor_variable.py::TestTensorVariable::test_long_variable_emulated_raises` | an emulated 64-bit variable raises | `DD › pm_dtype_decomps › a 64-bit integer variable cannot be emulated` |
| tinygrad: `runtime/test_dtype_spec.py` `_assert_eq` | an emulated float compares with a tolerance, "denormals are zero" | replaced by exact comparisons (D9): `DD › pm_dtype_decomps › narrow floats › an emulated narrow float keeps its subnormals, both ways` |
| tinygrad: `runtime/test_tensor_cores.py::TestTensorCores::test_tensor_cores_emulated_half` | tensor cores with emulated halves on the PYTHON device | dropped: the tensor core rewrite is `Tc`'s, the run is the executor's; `DD › pm_dtype_decomps › rewrites each kernel as its golden states, f2f's conversions in place › half_*.golden` covers the emulation of halves |
| tinygrad: `null/test_dtype_weak.py` (an emulated float constant), `null/test_uop_symbolic.py::test_mul_by_zero_casted_to_emulated_dtype` and the constant bit reinterpretation of an emulated float | folding of constants of emulated types | dropped here: `Uop_weak`'s and `Symbolic`'s sections |
| tinygrad: `codegen/decomp/dtype.py` `pm_float_decomp` (no test) | storage retyped to the unsigned integer of the width; vector accesses split per lane; loads widened, stores narrowed; bit reinterpretations of loads, from and to float32; casts rounded at the cast; arithmetic, stacks and lanes computed in float32 | `DD › pm_dtype_decomps › rewrites each kernel as its golden states, f2f's conversions in place › <type>_{add,mulsub,maximum,where,exp2,sqrt,sum,lt,from_float,to_float,from_char,to_char,flip,gather,pad,bitcast_to_storage,bitcast_from_storage,bitcast_sum}.golden` for each narrow float |
| tinygrad: `codegen/decomp/dtype.py` `pm_long_decomp` (no test) | 64-bit storage, indices, loads, stores, constants, comparisons, casts, shifts, selections, the other ALU operations and bit reinterpretations split into words | `DD › pm_dtype_decomps › rewrites each kernel as its golden states, f2f's conversions in place › {i64,u64}_*.golden` (26 kernels each, the division as the signed quotient and the unsigned remainder); `DD › pm_dtype_decomps › 64-bit storage holds two 32-bit words per element` |
| tinygrad: `codegen/decomp/dtype.py` `do_dtype_decomps`, `pm_dtype_decomps` (no test) | the types found are emulated in promotion order; an unsigned 64-bit integer goes with the signed one | `DD › pm_dtype_decomps › rewrites each kernel as its golden states, f2f's conversions in place › half_fp8e4m3_cast.golden`, `bfloat16_half_cast.golden`, `ulong_named_alone.golden`; `DD › pm_dtype_decomps › emulates a type told to as one the target lacks › *`; `DD › pm_dtype_decomps › unsigned 64-bit integers are emulated when the signed ones are`, `a target with every data type keeps its kernels`, `a kernel without narrow floats or 64-bit integers is kept`, `a setting that names no data type is refused` |
| tinygrad: `codegen/decomp/dtype.py` `f2f` (no test) | the conversions, and their only-narrow-float-and-float32 contract | `DD › f2f › *` (widening every code; narrowing at every float32 exponent's rounding cases, every 8-bit code's neighbours and drawn float32s; overflow; NaNs), `DD › f2f › f2f converts only between a narrow float and a float32` |
| tinygrad: `codegen/decomp/dtype.py` `f2f` and the CAST rule, D9's facets | flushed subnormals, a NaN narrowed to the one quiet NaN, two roundings from wide sources and from emulated 64-bit integers, negative zero in fnuz | `DD › pm_dtype_decomps › narrow floats › *`, one test per facet; `DD › f2f › narrowing keeps a quiet NaN quiet` |
| tinygrad: `runtime/test_dtype.py::TestFp8sConversions::test_cast_rounds`, `test_cast_nonfinite`, `runtime/test_dtype.py::TestBFloat16DTypeCast::test_cast_denormal_flushes`, `runtime/test_dtype.py::TestEmulatedHalf::test_cast_overflow`, `test_cast_underflow`, `test_cast_nan_payload` | an emulated cast rounds at the cast; infinities and NaNs reach each format's code; a bfloat16 subnormal flushes; a half overflows from its greatest value plus half an ulp; a half underflows below half a subnormal ulp of its least normal; a signalling NaN narrows to the quiet NaN | `DD › pm_dtype_decomps › narrow floats › a cast to an emulated float and back is the value rounded once`; `DD › pm_dtype_decomps › narrow floats › a 16-bit float overflows from its greatest value plus half an ulp, the tie to infinity` and `› an infinity and an overflow are e5m2's infinity and e4m3's greatest value; ...` (D508); `DD › f2f › narrowing keeps a signalling NaN a NaN`; the subnormals kept instead (D9): `› an emulated narrow float keeps its subnormals, both ways` |

## Symbolic

The suite is `Tolk.Symbolic` (`uop/symbolic/`), written `S` below. Its
group `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden` replays tinygrad's tests:
`gen/uop/symbolic.py` runs each test and records every simplification it asks
for (a rewrite by one of `symbolic.py`'s matchers, `simplify`,
`simplify_valid`), with its result and the bounds tinygrad gives the result.
The replay of a test, `<Class>.<test>`, checks that Symbolic makes the same
rewrite, that the bounds are the same, and that an integer graph keeps its
value at bindings of its leaves wherever nothing wraps, and a graph of
constants the value the machine computes: the claim tinygrad proves with z3.
The rendered strings of `helper_test_variable` are compared as nodes: tinygrad
evaluates each string into the node it checks, and the golden holds that node.
`S › sym › simplifies recorded random integer expressions as recorded`
replays 200 random expressions the same way, and `S › sym › laws` and
`Tolk.Shape › values` state the laws on
expressions that test support's `Expressions` generates, weak and at committed
widths.

tinygrad folds committed constants without wrapping them to their width, which
its own `TestModularWraparound` marks as expected failures; tolk reads
them at their width (D13). The replays whose folds differ from tinygrad's for
it check that each result is the machine's value instead, and name D13.

### tinygrad: null/test_uop_symbolic.py, test_symbolic_failures.py, test_simplify_valid_idx.py

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_uop_symbolic.py::TestSymbolic (every test but the four below, 185 tests) | `sym` of each expression and its bounds; `commutative` of each expected expression; `simplify`, `ssimplify`, `gcd` and `divide_exact` results | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestSymbolic test=<test>` |
| tinygrad: null/test_uop_symbolic.py::TestSymbolic::test_equality | equal expressions are one node, and operand order counts | `O › Identity › building a graph twice gives the same node`; `O › Identity › v keeps the order of a commutative operation's operands` |
| tinygrad: null/test_uop_symbolic.py::TestSymbolic::test_divide_exact_not | `divide_exact` gives up | `Tolk.Shape › divisibility › divide_exact is None where u does not divide exactly` |
| tinygrad: null/test_uop_symbolic.py::TestSymbolic::test_div_mod_zero | a division or remainder by 0 raises | `DM › raises Division_by_zero for a divisor that is always 0` (Divandmod's section) |
| tinygrad: null/test_uop_symbolic.py::TestSymbolic::test_variable_divmod | a variable bounded by another | dropped: a variable's bounds are numbers |
| tinygrad: null/test_uop_symbolic.py::TestSymbolicPickle (2 tests) | a variable survives pickling | dropped: pickling is Python's; a graph's text form round-trips in the graph format (`Tolk.Graph`'s suite) |
| tinygrad: null/test_uop_symbolic.py::TestSymbolicNumeric (9 tests) | a rewrite of a constant is its value, and bounds hold every value | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestSymbolicNumeric test=<test>`; `S › sym › laws › keeps the value of an integer expression where nothing wraps` |
| tinygrad: null/test_uop_symbolic.py::TestSymbolicVariables::test_simple, test_compound, test_dedup | `variables` lists each variable once, sorted | `Tolk.Shape › variables › variables are the variables u reads, each once, sorted by name` |
| tinygrad: null/test_uop_symbolic.py::TestSymbolicVariables::test_variable_min_eq_max_bind_folds | a bound variable of one value folds | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestSymbolicVariables test=test_variable_min_eq_max_bind_folds` |
| tinygrad: null/test_uop_symbolic.py::TestSymInfer::test_sym_infer, test_sym_infer_floordiv_floormod, test_sym_infer_truncdiv_truncmod, test_sym_infer_with_cast | `sym_infer` of sums, products, floor and truncating division, by 0 too, and casts | `Tolk.Shape › sym_infer › an integer is itself`; `Tolk.Shape › sym_infer › a node takes its variables' values`; `Tolk.Shape › sym_infer › divisions round as their operations say`; `Tolk.Shape › sym_infer › a cast converts without truncating to a width`; the rows by 0 are dropped: `sym_infer` simplifies first, and simplification keeps a value only where no divisor is 0 (`x // x` is 1), so a divisor 0 has no promised value |
| tinygrad: null/test_uop_symbolic.py::TestSymInfer::test_sym_infer_with_bitcast | `sym_infer` through bit reinterpretations | `Tolk.Shape › sym_infer › a bit reinterpretation reads the bits` |
| tinygrad: null/test_uop_symbolic.py::TestSymInfer::test_sym_infer_deeply_nested | `sym_infer` of an expression 200 deep | `Tolk.Shape › sym_infer › an expression nested 200 deep is evaluated` |
| tinygrad: null/test_uop_symbolic.py::TestInvalidIndex (8 tests, test_where_invalid_vconst among them), TestStoreLoadFolding, TestGatedUopGivenValid (2 tests), TestSymbolicRealWorld | invalid gates, store and load folding, gated index simplification, a real index | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=<Class> test=<test>`; the rendered text of test_resnet_half is Render's |
| tinygrad: null/test_uop_symbolic.py::TestSymbolic::test_size1_range | a range of one element leaves a store's loops and a reduction | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestSymbolic test=test_size1_range` |
| tinygrad: null/test_uop_symbolic.py::TestMoveWhereOnLoad::test_bool_index_preserves_dtype | the rewrite keeps a boolean index's type, which `type_verify` checks | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestMoveWhereOnLoad test=test_bool_index_preserves_dtype` (reading the golden checks every node's derived type) |
| tinygrad: null/test_uop_symbolic.py::TestMoveWhereOnLoad::test_negative_zero_fnuz | a selection of `-0.` moves into the gate of an fnuz load, and stays over its cast to float | `S › pm_move_where_on_load › moves a selection of -0. of a type that has none`; `› leaves a selection of -0. over a cast of a type that has none` |
| tinygrad: null/test_uop_symbolic.py::TestMoveWhereOnLoad::test_relu_needs_pos_zero | a selection moves through a maximum with `+0.`, never one with `-0.` | `S › pm_move_where_on_load › moves a clause through casts and maxima with 0`; `› leaves a maximum with -0.`; the simplification after it: `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestMoveWhereOnLoad test=test_relu_needs_pos_zero` |
| tinygrad: null/test_uop_symbolic.py::TestRangeSplitting::test_backedge_preserves_constant_condition | a constant backedge condition stays | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestRangeSplitting test=test_backedge_preserves_constant_condition`; `Tolk.Shape › symbolic › ordering › a backedge keeps a constant condition` |
| tinygrad: null/test_uop_symbolic.py::TestRangeSplitting::test_range_split_on_mod | `pm_split_ranges` | dropped here: `codegen/simplify.py`'s matchers, Simplify's section (L3) |
| tinygrad: null/test_uop_symbolic.py::TestBounds::test_unrolled_arange | bounds of an arange index | `O › vmin and vmax › of an unrolled arange's index follow each step` |
| tinygrad: null/test_uop_symbolic.py::TestBounds::test_where_float_consts | bounds of float selections and their casts | `O › vmin and vmax › of selections between float constants span them, one of a NaN unbounded` |
| tinygrad: null/test_uop_symbolic.py::TestFuzzFailure::test_fuzz_failure1, null/test_uop_symbolic.py::TestFuzzFailure (11 tests) | simplifying keeps the value at a binding | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestFuzzFailure test=test_fuzz_failure<n>` (the value law at the extremes and random bindings of every record) |
| tinygrad: null/test_simplify_valid_idx.py::TestValidIdxSimplification (every test but the two below, 13 tests) | `sym` with `pm_move_where_on_load` on gated loads; `simplify_valid` | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestValidIdxSimplification test=<test>` |
| tinygrad: null/test_simplify_valid_idx.py::TestValidIdxSimplification::test_simplex_const_term_keeps_lanes_aligned | a constant term of a clause's sum is no term to try at least 1, so each lane simplifies alike | `S › uop_given_valid › tries no constant term of a sum` |
| tinygrad: null/test_simplify_valid_idx.py::TestDropTrueGate::test_const_gate_clause_is_not_moved_to_load | a constant clause stays in the selection | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestDropTrueGate test=test_const_gate_clause_is_not_moved_to_load`; `S › pm_move_where_on_load › keeps a constant clause` |
| tinygrad: null/test_simplify_valid_idx.py::TestDropTrueGate::test_drop_true_gate_on_index | `indexing_simplify` drops a true gate | dropped here: `codegen/late/coalesce.py`, Codegen's section (L4) |
| tinygrad: null/test_simplify_valid_idx.py::TestImageSimplification (18 tests), TestImageStore | image indexing | dropped: images are not ported (README) |
| tinygrad: null/test_simplify_valid_idx.py::TestRangeShrink (9 tests) | the code generation pipeline shrinks guarded ranges | dropped here: `full_rewrite`, Codegen's section (L4) |

### tinygrad: null/test_const_folding.py, runtime/test_const_folding.py

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_const_folding.py::TestWeakConstFolding (4 tests: all but test_nan_compare, below), null/test_const_folding.py::TestBitcastConstFolding::test_out_of_range_source_value, test_scalar_bitcast | weak constants fold exactly; a bitcast of a constant folds | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=<Class> test=<test>` |
| tinygrad: null/test_const_folding.py::TestWeakConstFolding::test_nan_compare | `nan != nan` folds to true | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestWeakConstFolding test=test_nan_compare`; `Tolk.Shape › symbolic_simple › constants › an operation on constants of one type is its value, and stays where it has none` |
| tinygrad: null/test_const_folding.py::TestThreefryConstFolding::test_threefry | a threefry of constants folds once decomposed | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestThreefryConstFolding test=test_threefry` (the machine's value, D13) |
| tinygrad: null/test_const_folding.py::TestBitcastConstFolding::test_vec_bitcast | a bitcast of a stack of constants | dropped here: the lanes fold after devectorizing, `full_rewrite`, Codegen's section (L4) |
| tinygrad: null/test_const_folding.py::TestMovedConstFolding (5 tests), null/test_const_folding.py::TestReduceOpsConstFolding::test_sum_output_dtype | constant folding in `Tensor` programs | dropped: `Tensor` surface, the frontend is nx |
| tinygrad: runtime/test_const_folding.py::TestMovedConstFolding (2 tests), TestReduceOpsConstFolding (9 tests) | constant folding in `Tensor` programs run on a device | dropped: `Tensor` surface and execution |
| tinygrad: runtime/test_const_folding.py::TestTautologicalCompare (5 tests) | `x < x`, `x == x` and `x != x` on tensors | dropped: `Tensor` surface; the folds are `Tolk.Shape › symbolic_simple › zeros › x < x is false`, `Tolk.Shape › symbolic_simple › zeros › x = x is true, and x <> x false, for integers and booleans`, `Tolk.Shape › symbolic_simple › zeros › x <> x stays for floats, which may be NaN` |

### tinygrad: the tests of other files that other sections leave to Symbolic's

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_uop_graph.py::TestGraphRewriteConst (2 tests), null/test_uop_graph.py::TestGraphRewrite::test_commutative_work, test_consts_go_last_right_away, test_consts_go_last, null/test_uop_graph.py::TestUOpGraph::test_where_same_fold, test_where_const_fold | `sym` and `simplify` fold stacks, order operands, move constants last, fold selections | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=<Class> test=<test>` |
| tinygrad: null/test_uop_graph.py::TestModularWraparound (6 tests, xfail in tinygrad) | `simplify` folds constants modulo their width | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestModularWraparound test=<test>` (test_div, test_neg and test_payne_hanek_reduction_bug: the machine's value, D13, which tinygrad's own tests expect) |
| tinygrad: null/test_uop_symbolic.py::TestUOpResolve::test_rtruediv, test_float_direct, test_ssimplify, test_x_lt_x, test_plus_ordering_lt | `simplify` under `float`, `bool` and `ssimplify` | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestUOpResolve test=<test>` |
| tinygrad: null/test_uops.py::TestSafeCast (3 tests), null/test_uops.py::TestUOpMethod::test_cmp_self_folding_multidim | `simplify` removes casts, folds `x < x` on shaped nodes | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=<Class> test=<test>` |
| tinygrad: null/test_graph_rewrite.py::TestBottomUpRewrite::test_const_folding | bottom-up and top-down `symbolic_simple` reach one fold | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestBottomUpRewrite test=test_const_folding` (both directions are recorded) |
| tinygrad: null/test_graph_rewrite.py::TestEdgeCasesAndSpecialOperations::test_full_graph_rewrite_transcendental_edge_cases | `log2(-1)` folds to NaN and `1/0` to infinity | `Tolk.Shape › resolve › simplify folds log2 of -1 to NaN and the reciprocal of 0 to infinity` |
| tinygrad: null/test_dtype_weak.py::TestWeakPromotion::test_committed_const_conversion_folds, test_derivable_const_rounds_at_the_derived_width | a cast of a committed constant folds; `x * 1` and `x * -1` fold after a literal is rounded | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestWeakPromotion test=<test>` (`symbolic_simple` alone and with `pm_commit_weak`) |
| tinygrad: `null/test_uop_symbolic.py` (the eight `.render()` asserts) | the rewritten expression renders as written | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=<Class> test=<test>` for the rewrite; the text is Render's |

## Gpudims

The suite is `Tolk.Gpudims` (`codegen/gpudims/`), written `GD` below.
`grouped_dims.golden` holds every case of tinygrad's test, 392 sizes drawn
from a fixed seed against the bounds of real targets, and five edge cases: two
sizes merged to fill one bound exactly, sizes of 2^61 split across bounds of
2^60 and 2^61, two sizes of 2^32 that one bound of 2^31 - 1 cannot hold, and
two launches of four loops split under four bounds.
Each row gives the hardware indices and their sizes, and each loop's index as
an expression, or the exception tinygrad raises. tinygrad proves each case
one-to-one with z3; here `GD › grouped_dims › numbers each iteration once within its bounds, or refuses`,
with the golden's cases as examples, enumerates every launch of each case up
to 2^12 iterations and checks that each iteration is numbered exactly once, and
that each hardware index is within its bound, the first axis excepted when the
last one's divisors move onto it.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `null/test_gpudims.py::TestGroupedDims::test_grouped_dims` | sizes of 20 cases, reversal, splits, merges, and three `RuntimeError`s | `GD › grouped_dims › lays out each launch as its golden states › grouped_dims.golden` (the first rows); the z3 proof is `GD › grouped_dims › numbers each iteration once within its bounds, or refuses` (the golden's cases are its examples) |
| tinygrad: `null/test_gpudims.py::TestGroupedDims::test_grouped_direct_dims_are_ranges` | loops 2 and 3 of (2,3,4,5) are hardware ranges | `GD › grouped_dims › a loop that keeps its own axis is that hardware index` |
| tinygrad: `codegen/gpudims.py` `get_grouped_dims` on more loops than axes (no test at the pin) | 4 to 6 loops onto 2 or 3 axes, and 4 split onto 4; no bounds leaves every loop its own range | `GD › grouped_dims › lays out each launch as its golden states › grouped_dims.golden` (the four rows of 2 or 3 axes, the two of four bounds); `GD › grouped_dims › without bounds, every loop is its own hardware index`; `GD › grouped_dims › a split onto four axes drops the third and those after only if all are 1` (D520) |
| tinygrad: `null/test_gpudims.py::TestGroupedDims::test_symbolic_dims_cross_launch_limit` | `(1, n)` with `n` in [1, 4] under (4, 3) | `GD › grouped_dims › lays out each launch as its golden states › grouped_symbolic_crosses_a_limit_by_merging.golden` |
| tinygrad: `null/test_gpudims.py::TestGroupedDims::test_global_prod_max` | `global_prod_max` bounds workgroups by threads | `GD › group_gpudims › groups each kernel's loops as its golden states › group_gpudims_bounds_globals_by_threads.golden`, `group_gpudims_bounds_globals_by_merged_threads.golden`, `group_gpudims_bounds_globals_by_threads_alone.golden` |
| tinygrad: `null/test_gpudims.py::TestGroupedDims::test_grouped_mask_ranges` | the mask of a store that misses a thread index reads the hardware ranges, which share the loops' identities | `GD › group_gpudims › groups each kernel's loops as its golden states › group_gpudims_masks_by_hardware_ranges.golden` |
| tinygrad: `null/test_gpudims.py::TestGroupedDims::test_upcast_same_id_as_hardware` | an upcast range of a hardware range's identity stays | `GD › group_gpudims › groups each kernel's loops as its golden states › group_gpudims_keeps_an_upcast_of_a_hardware_identity.golden` |
| tinygrad: `null/test_gpudims.py::TestGroupedDims::test_execute_grouped_dims` | direct, merged and split launches, with identities shared across axis types, compute every output on the PYTHON device | `GD › grouped_dims › numbers each iteration once within its bounds, or refuses` (the launches, the golden's cases its examples); `group_gpudims_masks_by_hardware_ranges.golden` (identities shared); running the kernel is dropped: the PYTHON device is not ported (README) |
| tinygrad: `null/test_gpudims.py::TestGroupedDims::test_max_sizes_none` | no bounds | `GD › grouped_dims › lays out each launch as its golden states › grouped_dims.golden` (`None` rows) |
| tinygrad: `codegen/gpudims.py` `group_gpudims` (no test) | globals, locals, warps, masks | `GD › group_gpudims › groups each kernel's loops as its golden states › group_gpudims_*.golden` (17 kernels); `GD › group_gpudims › is None for each kernel its golden lists › group_gpudims_declines.golden`, `GD › group_gpudims › refuses a masked store of two indices › group_gpudims_failures.golden`; `GD › group_gpudims › writes what the kernel writes, each element once for each point of the indices its store uses` (generated kernels, writes counted with their repeats) |
| tinygrad: `codegen/gpudims.py` `pm_range_to_special` (no test) | hardware ranges become indices named by their axis, and leave the ends that closed them | `GD › pm_range_to_special › makes each kernel's hardware indices as its golden states › range_to_special_*.golden` (3 kernels); `GD › grouped_dims › lays out each launch as its golden states › grouped_dims.golden` (each row's indices, made indices) |
| tinygrad: `codegen/gpudims.py` `_split_dims` on a symbolic size or fewer than three bounds (`ValueError`, `AssertionError`, `IndexError`) | README, CPython rows: "cannot limit dim" | `GD › grouped_dims › lays out each launch as its golden states › grouped_dims.golden` (the `IndexError` rows); `GD › grouped_dims › refuses a symbolic size it must split › grouped_symbolic_failures.golden` |
| tinygrad: `codegen/gpudims.py` `group_gpudims` with a symbolic warp (`ValueError`) | README, CPython rows: the warp's bound is its size's upper bound | `GD › group_gpudims › keeps a symbolic warp on its own axis › group_gpudims_symbolic_warp.golden` |

## Gater

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `codegen/late/gater.py` (no test file covers every rule) | the rules on `INDEX` and `SHRINK` whose first index is gated, for loads and stores, which ungate every index under that gate; the alternative of a gated load; the selection fold; a gated index ordered after effects, one gated again, and an offset computed from one; and the accesses no rule matches, a selection of a converted load or of a load gated by a negation among them | `Tolk.Gater › pm_move_gates_from_index › moves each access's gate as its golden states › moves.golden` (36 cases, `*_kept` for the accesses left alone) |
| tinygrad: `codegen/__init__.py` `full_rewrite_to_sink` (the "move gates from index" pass) | the pass on compiled kernels: padded loads on the CPU and on CUDA, a padded convolution, a gated store into workgroup memory, a padding of emulated longs | `Tolk.Gater › pm_move_gates_from_index › moves each access's gate as its golden states › pad_moved.golden`, `pad_value_moved.golden`, `conv_moved.golden`, `pad_cuda_moved.golden`, `sum_group_moved.golden`, `pad_long_emulated_moved.golden` |
| tinygrad: `null/test_uops.py::TestGatedStoreRewrite::test_tiny_gate_store`, `test_gate_some_stores` | a store through a gated index is gated, then becomes `IF`/`STORE`/`ENDIF` | the gate: `Tolk.Gater › pm_move_gates_from_index › moves each access's gate as its golden states › moves.golden › case=index_store`; the `IF` and `ENDIF`: dropped here, `codegen/__init__.py`'s `pm_linearize_cleanups`, in `Codegen`'s suite |
| tinygrad: `null/test_uops.py::TestGatedStoreRewrite::test_store_back_loaded_value`, `test_nested_store_back_loaded_value` | storing a selection of the loaded value and another stores the other where the selection does not keep the load, nested selections by the conjunction of the outer and the inner's negation | `Tolk.Symbolic › sym › stores ›` "storing where g alt (load index) stores alt where g holds", "storing where g (load index) alt stores alt where g does not hold", "storing nested selections of the load stores where both apply" |
| tinygrad: `runtime/test_ops.py::TestOps::test_pad_value_after_cast` | a pad of a converted value by a value the source type does not hold keeps that value | `Tolk.Gater › pm_move_gates_from_index › keeps the value of a selection of a converted gated load of`, `› keeps the value of a selection of a gated load of any type converted to any other` |
| tinygrad: `runtime/test_ops.py::TestOps::test_pad_negative_zero` | a pad by `-0.` keeps its sign | `Tolk.Codegen › signed zeros › a pad and a selection of signed zeros keep the interpreter's bits` |
| tinygrad: `runtime/test_ops.py::TestOps::test_nll_loss_unbatched` | a loss of an unbatched input | dropped: `Tensor` surface, the frontend is nx |
| tinygrad: `runtime/test_effect.py::TestEffectRetention::test_after_gated_read_nested_gate` | a read through an index gated, ordered after a store, and gated again reads nothing where either gate fails, and the store still runs | the gates: `Tolk.Gater › pm_move_gates_from_index › moves each access's gate as its golden states › moves.golden › case=gated_after`, `case=nested_gate`, `case=nested_gate_after`, and `› leaves no invalid value in the address of an access of one index`; the read and the store: `› keeps each load's value and each store's writes` (indices ordered after a store among its accesses) |
| tinygrad: `runtime/test_dtype.py::TestDType::test_pad_vector_rows` | a padding of rows of each type reads 0 in the added row, an emulated long's words read through offsets of a gated index among them | the offsets: `Tolk.Gater › pm_move_gates_from_index › moves each access's gate as its golden states › pad_long_emulated_moved.golden`, `moves.golden › case=offset_index`; `› leaves no invalid value in the address of an access of one index`, `› leaves no invalid value in an address of each kernel`, `› keeps each load's value and each store's writes` (offset indices among its accesses); running each type is dropped here: it runs a kernel on a device |
| law | no load or store through a first index gated by `Invalid` remains; no address of an access of one index, nor of a kernel's, holds `Invalid`; each load keeps its value and each store its writes; the pass is idempotent | `Tolk.Gater › pm_move_gates_from_index › leaves no access through a first index gated by invalid`, `› leaves no invalid value in the address of an access of one index`, `› leaves no invalid value in an address of each kernel`, `› keeps each load's value and each store's writes`, `› is idempotent` |

## Linearizer

The kernel goldens are compiled by tinygrad (`gen/codegen/late/linearizer.py`
lists them) and recorded at the pass each test applies: `<kernel>.golden` at
`linearize`, `<kernel>_unsplit.golden` at the final rewrite (for
`pm_split_ends`), `<kernel>_unchained.golden` at `add_control_flow`.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `codegen/late/linearizer.py` `linearize` (no test file pins the order) | the order of a compiled kernel: depths, the kind priorities, parameters by slot, ties in topological order | `Tolk.Linearizer › linearize › without tuple_order, orders each kernel as its golden states › <kernel>_linear.golden` for 18 kernels (matmul with and without opts, softmax, a padded convolution, two reductions, a transpose, a symbolic size, a dependent loop bound, a CUDA reduction through workgroup memory with a barrier, a CUDA matmul with locals, four runtime kernels, four do-while loops) |
| tinygrad: `linearize` priorities | each rule of the ideal order on a graph built for it | `Tolk.Linearizer › linearize › without tuple_order, orders each kernel as its golden states › orders.golden` (16 cases) |
| tinygrad c22edff: `helpers.py` `TUPLE_ORDER` | nodes of equal priority ordered by their structure, tolk's default (D468) | `Tolk.Linearizer › linearize › lists nodes that tie in the order of their structure` |
| tinygrad: `linearize` `DEBUG_LINEARIZE` | each node printed with its position, operation, ranges and priority | `Tolk.Linearizer › linearize › under debug_linearize, prints each node as its golden states › debug_linearize.golden`; `› without debug_linearize, prints nothing` |
| tinygrad: `null/test_linearizer.py::TestLinearizerRewrite::test_range_order` | ranges sort by axis type, then identity, of several parts too, and `do_split_ends` nests them in that order, the greatest innermost | `Tolk.Linearizer › pm_split_ends › ranges nest by axis type, then identity`; `› ranges of one identity and different axis types nest by axis type` (a prefix before its extensions) |
| tinygrad: `add_control_flow` | siblings chained by dependency then position, a loop's first child after its range, the sink's first child first | `Tolk.Linearizer › add_control_flow › chains each kernel's loops as its golden states › chains.golden` (10 cases) and `› <kernel>_chained.golden` for 11 kernels |
| tinygrad: `add_control_flow` (`assert r not in deps[x]`) | a range that would run after a loop depending on it is refused | `Tolk.Linearizer › add_control_flow › a range that would run after a loop depending on it is rejected` |
| tinygrad: `pm_split_ends` | an end split into one end per range, the greatest innermost; ranges of other sources; repeated ranges once; an end of no range | `Tolk.Linearizer › pm_split_ends › splits each kernel's ends as its golden states › splits.golden` (12 cases) and `› <kernel>_split.golden` for 8 kernels |
| tinygrad: `null/test_linearizer.py::TestLinearizerRewrite::test_dependent_loop_bound` | a loop bounded by a load: ranges, stores and ends in order, the ends closing the ranges in reverse | `Tolk.Linearizer › linearize › without tuple_order, orders each kernel as its golden states › dependent_loop_bound_linear.golden`, `Tolk.Linearizer › add_control_flow › chains each kernel's loops as its golden states › dependent_loop_bound_chained.golden` |
| tinygrad: `null/test_linearizer.py::TestLinearizerRewrite::test_reduction`, `test_kernel_info` | a program compiles; its name and opts | dropped here: `to_program` end to end, `Codegen`'s suite |
| tinygrad: `null/test_linearizer.py::TestLinearizer` (9 tests), `TestLinearizerRenderers` (2 tests) | load dedup, zero folding, gates, accumulator types, reduce upcasts, locals with upcasts, all through `to_program` | dropped here: the expander, devectorizer and opts, in `Codegen`'s and `Postrange`'s suites |
| tinygrad: `null/test_linearizer_failures.py::TestLinearizerFailures::test_fail_1`, `runtime/test_linearizer_dumb.py::TestLinearizerFailure::test_failure_beam_mnist` | a kernel compiles through `to_program` | dropped here: `Codegen`'s suite |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_late_bias_load` | a bias is loaded after the reduction's loop ends | `Tolk.Linearizer › linearize › without tuple_order, orders each kernel as its golden states › late_bias_load_linear.golden` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_two_nested_range_alt_indexing` | an ALU and a load sit between the two ranges | `Tolk.Linearizer › linearize › without tuple_order, orders each kernel as its golden states › two_nested_range_alt_indexing_linear.golden` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_range_outer_op_before_phi` | one load, besides those of the kernel's packed arguments, is placed before the range | `Tolk.Linearizer › linearize › without tuple_order, orders each kernel as its golden states › range_outer_op_before_phi_linear.golden` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_sibling_loops_shared_value` | a value two loops in a loop read is placed before both | `Tolk.Linearizer › linearize › without tuple_order, orders each kernel as its golden states › sibling_loops_shared_value_linear.golden`, `add_control_flow › chains each kernel's loops as its golden states › sibling_loops_shared_value_chained.golden` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_simple_unroll_no_between_phi_dependencies` | register stores fed by ALUs sit inside the loop | `Tolk.Linearizer › linearize › without tuple_order, orders each kernel as its golden states › simple_unroll_linear.golden` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer` (the 10 other tests) | buffer dedup, range collapse, casts, launch dimensions, folds, grouped stores, on a device | dropped here: scheduling, the expander, `Gpudims` and execution, in their modules' suites |
| tinygrad: `runtime/test_wait_loop.py::TestWaitLoop::test_wait_loop`, `test_nested_loop_in_range`, `test_two_sequential_loops`, `test_wait_loop_spec` | do-while loops (`BACKEDGE`), alone, in a range and in sequence; tolk adds one nested in another | `Tolk.Linearizer › linearize › without tuple_order, orders each kernel as its golden states › wait_loop_linear.golden`, `nested_loop_linear.golden`, `two_loops_linear.golden`, `loop_in_loop_linear.golden`, and their `_chained` goldens under `add_control_flow`; their execution belongs to the execution tests |
| tinygrad: `runtime/test_wait_loop.py::TestWaitLoop::test_loop_carried_registers`, `test_loop_carried_weighted_registers`, `test_register_pressure_loop`, `runtime/test_wait_loop.py::TestVolatileLoops::test_async_wait_ext` | register pressure and a volatile host signal | dropped here: register allocation (ISA, excluded) and execution |
| law | `linearize` is a topological order of the sink's nodes, the sink last, with and without `tuple_order`; after `pm_split_ends` and `add_control_flow`, loops nest and a range's body runs inside its loop; `pm_split_ends` leaves one range per end, closes the same ranges, and is idempotent | `Tolk.Linearizer › a linearized kernel` (3 properties), `› linearize` (3) and `› pm_split_ends` (3), over generated loop trees, the kernel goldens as examples |

## Regalloc

The suite is `Tolk.Regalloc` (`codegen/late/regalloc/`), on the toy instruction
set of `support/toy.ml`. `support/allocation.ml` holds an allocated list
against the list it comes from.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `codegen/late/regalloc.py` (no test) | a list computes the same on physical registers as on virtual ones | changed (D542): `Tolk.Regalloc › values` (every test) |
| tinygrad: `codegen/late/regalloc.py` (no test) | what fits the registers stays in them | changed (D543): `Tolk.Regalloc › registers` (every test) |

## Simplify

The suite is `Tolk.Simplify` (`codegen/simplify/`), written `SI` below.
Each matcher's group holds, under its "… as its golden states" group, kernels
tinygrad compiles, recorded where a pass running one of the matchers receives
them, with what the matcher alone makes of each: `pm_load_collapse`,
`pm_split_ranges` and `pm_simplify_ranges` at their codegen passes on the CPU
renderer, and `pm_reduce_simplify` where the scheduler collapses reductions
(`get_kernel_graph`); and hand-built cases of the matcher, each rewritten
alone, from a fresh context for the two that read one. Its laws check that
every reduction rewrite keeps the value of what it rewrites, at bindings of
its variables, ranges, parameters and storage, on every case at once and on
generated sums; and that every range rewrite keeps what a kernel writes
(`Interpreter.writes`), on the cases but those holding a stage, which the
interpreter does not evaluate, the recorded kernels and generated kernels.
`pm_reduce_collapse`'s law on generated sums flattens their ranges first, as
`pm_reduce_simplify` does: alone, it refuses a sum over a range of one trip.
`pm_simplify_ranges`' law starts from the symbolic pass the pipeline
runs before it: a guard that holds everywhere would grow a range to it
(`SI › pm_simplify_ranges › simplifies each case and kernel as its golden
states › simplify_ranges.golden › case=guard_beyond_size`).

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_uop_symbolic.py::TestRangeSplitting::test_range_split_on_mod | a range taken modulo 2 splits, and the enclosing end closes the parts | `SI › pm_split_ranges › splits each case and kernel as its golden states › split_ranges.golden › case=nested_sink`; `SI › pm_split_ranges › keeps what each recorded case writes` |
| tinygrad: null/test_uop_graph.py::TestReduceCollapse::test_multi_range_reduce_add | a sum of a sum over two ranges is the sum of two sums | `SI › pm_reduce_collapse › collapses each case as its golden states › reduce_collapse.golden › case=sum_of_a_sum_over_two_ranges` |
| tinygrad: null/test_uop_graph.py::TestReduceCollapse::test_lt_lift_skips_unsigned | `x + y < c` and `x * y < c` are solved for `x` at int32, not at uint32, whose sum and product wrap | `SI › pm_reduce_collapse › a comparison of an unsigned sum or product is left, as it wraps`, `› a comparison of an int32 sum is solved for x` |
| tinygrad: runtime/test_custom_kernel.py::TestCustomKernel::test_reg_stage_of_padded_value | a range a stage closes, alone or within the expression a split makes of it, is not shrunk to a guard | `SI › pm_simplify_ranges › simplifies each case and kernel as its golden states › simplify_ranges.golden › case=guard_of_a_stage_range` (`split=False`), `case=guard_of_a_split_stage_range` (`split=True`); the values the kernel computes are Codegen's section (L4) |
| tinygrad: runtime/test_symbolic_ops.py::TestSymbolicOps::test_expand_reduce | a sum, product or maximum of a float with an infinity, or of a bool, over a broadcast of a variable size from 0 is the reduction of the same concrete size, its identity at 0 | `SI › pm_reduce_unparented › a reduction keeps its value over a range that may run no time`; `Tolk.Codegen › reductions over a variable size`; `SI › pm_reduce_unparented › removes each case's ranges as its golden states › reduce_unparented.golden › case=bool_sum_over_an_unused_range`, `bool_product_over_an_unused_range`, `maximum_over_a_range_that_may_be_empty` |
| tinygrad: null/test_uop_graph.py::TestReduceCollapse::test_reduce_shapeless_const_unroll | a sum of a constant over an unroll range is the constant times its size | `SI › pm_reduce_unparented › removes each case's ranges as its golden states › reduce_unparented.golden › case=sum_over_an_unroll_range`; that no reduction survives `full_rewrite` is Codegen's section (L4) |
| tinygrad: null/test_simplify_valid_idx.py::TestRangeShrink (9 tests, test_range_shrink_ignores_ungated_read among them) | ranges a store guards shrink to their greatest guard, unless an effect runs unguarded at them or they are reduced; a read neither guards nor keeps a range | `SI › pm_simplify_ranges › simplifies each case and kernel as its golden states › shrink_<case>_simplified.golden` (each case recorded where it reaches `simplify ranges`); the ranges left after `full_rewrite` are Codegen's section (L4) |
| tinygrad: null/test_arange.py::TestArange::test_cat_complexity, test_tri_complexity | an arange or a mask compiles to few operations | the collapse: `SI › pm_reduce_simplify › computes each case and kernel as its golden states › arange_collapsed.golden`, `triu_collapsed.golden`; the estimates after `compile_linear` are Codegen's and Renderer's sections (L4) |
| tinygrad: null/test_schedule.py::TestSchedule::test_arange_sum, test_arange_sum_alt, test_permute_arange, test_arange_transposed, test_arange_index | aranges fuse and collapse | the collapse: `SI › pm_reduce_simplify › computes each case and kernel as its golden states › arange_sum_collapsed.golden`, `arange_transposed_collapsed.golden`, `arange_index_collapsed.golden`; the kernel counts are the scheduler's section (L6) |

## Coalesce

The suite is `Tolk.Coalesce` (`codegen/late/coalesce/`), written `C`
below. `<kernel>.golden` is the sink that `memory_coalescing` receives when
tinygrad compiles a kernel (for Clang, and for CUDA where the kernel needs
workgroups), and `_coalesced` and `_cuda` its result for a renderer with
vector accesses and for CUDA's, which merges 16-bit floats copied into local
memory into vectors of eight. The hand-built cases are `accesses.golden` for
`memory_coalescing` and `indices.golden` for `indexing_simplify`. Without
vector accesses and under `DMC`, the kernels and the hand-built cases are
returned as they are (two properties with them as examples).

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_basic` | an upcast elementwise add loads and stores four floats at once | `C › memory_coalescing › merges each kernel's accesses as its golden states › basic_coalesced.golden`, which holds its (2, 1) loads and stores of four floats |
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_multidim` | two upcasts | `C › memory_coalescing › merges each kernel's accesses as its golden states › multidim_coalesced.golden`, which holds its (4, 2) loads and stores of four floats |
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_unaligned_load` | loads shifted by one element are not merged, the store is | `C › memory_coalescing › merges each kernel's accesses as its golden states › unaligned_load_coalesced.golden`, which holds its (0, 1) loads and stores of four floats |
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_multidim_unaligned_load` | the same over two upcasts | `C › memory_coalescing › merges each kernel's accesses as its golden states › multidim_unaligned_load_coalesced.golden`, which holds its (0, 2) loads and stores of four floats |
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_sometimes_unaligned` | a convolution whose loads are aligned only sometimes | `C › memory_coalescing › merges each kernel's accesses as its golden states › sometimes_unaligned_coalesced.golden`, which holds its (0, 0) loads and stores of four floats |
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_multidim_sometimes_unaligned` | the same with the output upcast too | `C › memory_coalescing › merges each kernel's accesses as its golden states › multidim_sometimes_unaligned_coalesced.golden`, which pins tinygrad's `(1, 1)` |
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_expand` | an expanded operand is not contiguous | `C › memory_coalescing › merges each kernel's accesses as its golden states › expand_coalesced.golden`, which holds its (0, 1) loads and stores of four floats |
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_heterogeneous` | one operand aligned, the other not | `C › memory_coalescing › merges each kernel's accesses as its golden states › heterogeneous_coalesced.golden`, which holds its (1, 1) loads and stores of four floats |
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_aligned_variable` | an offset by a variable times 4 | `C › memory_coalescing › merges each kernel's accesses as its golden states › aligned_variable_coalesced.golden`, which holds its (2, 1) loads and stores of four floats |
| tinygrad: `null/test_gen_float4.py::TestFloat4::test_float4_unaligned_variable` | an offset by a variable times 2 | `C › memory_coalescing › merges each kernel's accesses as its golden states › unaligned_variable_coalesced.golden`, which holds its (1, 1) loads and stores of four floats |
| tinygrad: `null/test_uops.py::TestMemoryCoalescing::test_volatile_view_not_coalesced` | a volatile parameter viewed at another type is never merged | `C › memory_coalescing › leaves as it is › a volatile parameter viewed at another type`; `C › memory_coalescing › merges each kernel's accesses as its golden states › accesses.golden › case=volatile_view` |
| tinygrad: `null/test_uops.py::TestLowerIndexDtype::test_gated_shrink_lowers_to_selected_width` | lowering the index width of a gated `SHRINK` | dropped here: `pm_lower_weak` is `Uop_weak`'s |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_load_dedup` | overlapping reads load each element once | `C › memory_coalescing › merges each kernel's accesses as its golden states › load_dedup_coalesced.golden` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_grouped_store_locals_and_globals` | with locals, both the local and the global stores of a matmul are vectors | `C › memory_coalescing › merges each kernel's accesses as its golden states › grouped_store_coalesced.golden` (on CUDA). The barrier and `IF` counts are the linearizer's |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_reduce_upcast`, `runtime/test_linearizer.py` `test_simple_unroll_no_between_phi_dependencies`, `runtime/test_kernel_opts.py` upcast cases | registers, phis and opts of whole programs | dropped here: they pin the expander, the linearizer and the opts (skipped in tinygrad where marked) |
| tinygrad: `null/test_simplify_valid_idx.py::TestValidIdxSimplification::test_cumsum`, `test_simplify_within_valid1`, `test_valid_becomes_const1`, `test_valid_becomes_const2`, `test_valid_with_non_const_rhs` | an index simplified under its gate | `C › indexing_simplify › simplifies each index as its golden states › indices.golden › case=cumsum`, `within_valid`, `becomes_constant`, `becomes_constant_nested`, `non_constant_bound`: the same gated loads through `indexing_simplify` alone (tinygrad runs them through `sym` and `pm_move_where_on_load`, Symbolic's) |
| tinygrad: `null/test_simplify_valid_idx.py::TestValidIdxSimplification::test_simplify_within_valid2`, `test_bitwise_and_is_not_a_valid`, `test_valid_order_matters1`, `test_valid_order_matters2`, `test_valid_stronger_bound_first`, `test_simplify_valid_from_div`, `test_load_in_valid` | `simplify_valid` and `sym` | dropped here: Symbolic's section |
| tinygrad: `null/test_simplify_valid_idx.py::TestImageSimplification` (16 tests), `test_drop_non_monotonic_window`, `test_drop_gate_committed_in_the_index_pass`, `null/test_simplify_valid_idx.py::TestImageStore::test_half_store_converts_lane_by_lane` | image indices, image valid dimensions and image stores | dropped: image paths are excluded (README) |
| tinygrad: `null/test_simplify_valid_idx.py::TestDropTrueGate::test_drop_true_gate_on_index` | an index gated by `True` loses its gate | `C › indexing_simplify › simplifies each index as its golden states › indices.golden › case=true_gate`: `indexing_simplify` alone keeps the gate; `sym`, which tinygrad composes with it, drops it (Symbolic's section) |
| tinygrad: `null/test_simplify_valid_idx.py::TestDropTrueGate::test_const_gate_clause_is_not_moved_to_load`, `TestRangeShrink` (9 tests) | `pm_move_where_on_load`, range shrinking | dropped here: Symbolic's and Simplify's sections |
| tinygrad: `codegen/late/coalesce.py` `memory_coalescing` | the grouping key (op, buffer, base, gate, argument), the lengths per element type, `must_divide`, `DMC`; narrowed (D261): `ALLOW_HALF8` is the renderer's `half8`, for copies into local memory | `C › memory_coalescing › merges each kernel's accesses as its golden states › accesses.golden` (58 cases, against `accesses_coalesced`, and against `accesses_cuda` under `C › memory_coalescing › vectors of eight 16-bit floats`); `C › memory_coalescing › without vector accesses, returns the kernel as it is`; `C › memory_coalescing › lengths`; `C › memory_coalescing › under Setting.dmc, returns the kernel as it is` |
| tinygrad: `codegen/late/coalesce.py` `memory_coalescing`, the DSP lengths | 128 down to 4 elements, unaligned | dropped: the DSP is excluded (README) |

## Postrange

The suite is `Tolk.Postrange` (`codegen/opt/postrange/`), written `PR`
below. A kernel golden is the sink that compiling a real kernel hands to
`apply_opts`. `cases.golden` lists 334 cases, each a kernel, a renderer
(`renderers.golden`: CPU, Metal, CUDA sm_89 and AMD gfx1100, the last three
with their tensor cores), the optimisations asked for, the settings, and
tinygrad's outcome. An accepted case's graph golden is what `apply_opts`
returns (`PR › apply_opts › optimises each recorded kernel as its golden
states`). A refused case also checks that the refused optimisation leaves the
scheduler as it was (`PR › apply_opt › a refused optimisation leaves the
scheduler as it was`), and `axes.golden` is the scheduler's view after the
optimisations: every axis query, the coloured shape, and the axes the last one
made (`PR › axes › the axis queries after each recorded case's optimisations
answer as its golden states`). tinygrad's runtime tests compare the outputs of
a kernel run with and without the optimisations. Here the interpreter compares
the writes, before and after, of every accepted case it can evaluate but those
of matmul and double_reduce, a group per kernel and a test per case (`PR ›
apply_opt › optimising keeps a kernel's writes`). The fuzzer applies 400
random sequences to ten small kernels (`PR › apply_opt › each random
optimisation is refused as a whole or keeps the kernel's writes`).

Cases are named in the table below by their `cases.golden` row. tinygrad's
`Tensor.rand(...).realize()` inputs become `Tensor.empty`, which schedules
the same kernels.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `runtime/test_kernel_opts.py::test_padto_arg` (`True`) | an axis or argument that is no integer | dropped: `Opt.t`'s fields are integers and its split targets a closed type (static types, Opt's section); the integer arguments are `swap_invalid_arg_0`, `swap_invalid_arg_1`, `padto_arg_*` |
| tinygrad: `runtime/test_kernel_opts.py::test_grouped_reduce_with_local_upcast_padto` | groups with pads and full splits | `sum_and_max_grouped`, `flip_pad_sum_grouped`, `strided_conv_grouped` |
| tinygrad: `runtime/test_kernel_opts.py::test_unrolled_padded_cumsum` | | `cumsum_unrolled_padded` |
| tinygrad: `runtime/test_kernel_opts.py::test_upcasts` | | `elementwise_upcast_2`, `_4`, `_8`, `elementwise_full_upcast` |
| tinygrad: `runtime/test_kernel_opts.py::test_matmul_upcast_group` | | `matmul_0` to `_8`, `matmul_upcast_group` |
| tinygrad: `runtime/test_kernel_opts.py::test_padto_matmul`, `test_padto_upcasted_not_ok` | pads, and a pad of an upcast axis refused | `padto_matmul_*`, `padto_upcasted_*` (`_6` to `_8` refused) |
| tinygrad: `runtime/test_kernel_opts.py::test_padto_where_multioutput` | pads under sums, maxima, casts, comparisons and two outputs | `padto_shrunk_*`, `padto_exp_sum*`, `padto_compare_sum*`, `padto_max_*`, `padto_where*` |
| tinygrad: `runtime/test_kernel_opts.py::test_padto_group_full_unroll_sum`, `test_padto_unrolled_sum`, `test_padto_unrolled_max`, `test_padto_unrolled_upcast`, `test_padto_unrolled_prod` | | `padto_group_full_unroll_sum`, `padto_unrolled_*` |
| tinygrad: `runtime/test_kernel_opts.py::test_padto_nested_reduce` | the pad's gate and the inner reduction's identity | `padto_nested_*`; the values `wanna_output` checks are the writes law's |
| tinygrad: `runtime/test_kernel_opts.py::test_padto_unindexed_reduce`, `test_padto_reduce_identity`, `test_padto_masked_reduce` | | `padto_unindexed_*`, `padto_twice`, `padto_all`, `padto_masked_*`, `padto_prefix_masked_sum` |
| tinygrad: `runtime/test_kernel_opts.py::test_padto_cmpeq_sum` | a padded sum of an equality counts no padding lane, where both sides read 0 | dropped: a device run; the pad gates its loads as `padto_*` record |
| tinygrad: `runtime/test_kernel_opts.py::test_padto_arg` | a multiple of at most 1 | `padto_arg_0` to `_2` |
| tinygrad: `runtime/test_kernel_opts.py::test_color_shapes_with_local` | the colour of each axis | `color_shapes_*`; `PR › axes › colored_shape colours each axis by its role, and get_optimized_ast's name holds no colour › colors.golden` |
| tinygrad: `runtime/test_kernel_opts.py::test_arange_opts`, `test_top_split_non_reduce_axis`, `test_double_sum_group` | | `arange_local*`, `top_split_upcast`, `double_sum_*` (a group inside a serial reduction, D89; `double_sum_unroll_group` and `double_sum_unrolled_group`, inside an unrolled one, refused) |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores`, `test_tensor_cores_codegen` | each tensor core of each renderer, on its own dimensions | `tc_<renderer>_<n>_basic` for every tensor core; the rendered instructions are the renderers' (L5) |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_padded_uops` | a pad only from `tc_opt=2`, never a pad of more than four times the work | `tc_<renderer>_0_padded_*`, `_small_n`, `_small_m`, `_small_k`, on each renderer's first tensor core |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_extra_locals`, `test_tensor_cores_upcast_shared_axis` | optimisations after a tensor core | `tc_<renderer>_tiled_extra_locals`, `tc_<renderer>_batched_upcast`, `tc_<renderer>_half_128_*` |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_padto_warp`, `test_tensor_cores_failed_padto`, `test_tensor_cores_nested_reduce`, `test_tensor_cores_contracted_m` | refusals after or in a tensor core; a failed pad leaves the kernel | `tc_<renderer>_padto_warp`, `_failed_padto`, `_nested_reduce`, `_contracted_m`, each checked to leave the scheduler as it was |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_group_reduce` | a group of the reduce axis a tensor core leaves, by 2 and 4, from the top or not, on four tiles of K, whatever lanes of K the core takes | `tc_<renderer>_group_2`, `_2_top`, `_4`, `_4_top`; their values on a device are dropped here (execution, L5) |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_padto_unroll`, `test_tensor_cores_padto_masked_operand`, `test_tc_shape_padded`, `test_tc_padto_full_upcast` | | `tc_<renderer>_padto_unroll`, `_padto_shifted_operand`, `_padto_masked_operand`, `_shape_padded`, `_padto_full_upcast` |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_multi_reduce` | the nine choices of axes of a convolution | `tc_metal_conv_0` to `_8` |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_unroll_phi`, `test_tensor_cores_unroll_casted_phi_with_children` | an unroll after a tensor core | `tc_<renderer>_unroll`, `tc_<renderer>_unroll_relu`; where the accumulator lives is the expander's (L4, Codegen) |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_nan`, `test_tensor_cores_emulated_half`, `test_tensor_cores_partial_sum_in_accumulator` | values computed on a device | dropped here: execution on a device |
| tinygrad: `ALLOW_TF32` on CUDA (`postrange.py` `Scheduler._apply_tc_opt`) | a float tensor core only with TF32 allowed | `tc_cuda_5_basic` (allowed), `tc_cuda_float_without_tf32` (refused) |
| tinygrad: `null/test_custom_kernel.py::test_gemm_group_refused`, `test_gemm_unroll_refused`, `test_loop_acc_gemm_tc_refused` | a serial loop cannot be grouped or upcast, and takes no tensor core | `custom_gemm_group`, `custom_gemm_unroll`, `tc_amd_loop_acc_tc` |
| tinygrad: `null/test_postrange.py::TestReductionAxes::test_weak_reduction_membership` | a reduction's role comes from the reduction that closes its range, whatever its type or identity: axes, reduce ranges and upcastable axes of both roles | `axes.golden` (every row: `axis_types`, `reduce_axes`, `upcastable_dims`, `upcastable_reduce_dims`); `PR › apply_opts › hand-optimises a kernel that asks for nothing, after making its weak outputs global` |
| tinygrad: `null/test_postrange.py::TestReductionAxes::test_reduction_bound_is_not_reduced` | a range a reduction's bound reads is not reduced, and padding it masks the read, not the reduction | `padto_reduction_bound` (its graph and `axes.golden` row) |
| tinygrad: `null/test_postrange.py::TestReductionAxes::test_upcast_both_roles` | an output and a reduce axis upcast alike, coloured alike | `upcast_both_roles` (`axes.golden`: `axis_types`, `colored_shape`) |
| tinygrad: `null/test_postrange.py::TestReductionAxes::test_upcast_limits_follow_reduction_role` | 16 lanes of an output axis, 32 of a reduce axis | `upcast_16`, `upcast_over_16`, `unroll_32`, `unroll_over_32` |
| tinygrad: `null/test_postrange.py::TestReductionAxes::test_group_shared_memory_excludes_reduction_upcasts` | a group's shared memory counts the output's lanes, not the reduction's | `group_beside_unrolled_reduce` on a renderer of 16 shared bytes |
| tinygrad: `null/test_postrange.py::TestReductionAxes::test_nested_reduction_group_refused` | a group inside another reduction is refused | `double_sum_unrolled_group` (refused); inside a serial one tolk groups (D89): `double_sum_group`, `double_sum_group_twice` |
| tinygrad: `null/test_postrange.py::TestReductionAxes::test_execute_upcast_reduction` | an output and a reduce axis upcast compute the sums | `PR › apply_opt › optimising keeps a kernel's writes` (`upcast_both_roles` among them) |
| tinygrad: `runtime/test_custom_kernel.py::test_local_reduce` | reduced local and warp axes | `local_sum_axes`, `warp_sum_axes` (`axes.golden`) |
| tinygrad: `runtime/test_custom_kernel.py::test_split_range_id_free_of_loop` | a split's new axis takes an identity after a loop's | `loop_counter_upcast` (`made`: `2:2:UPCAST`) |
| tinygrad: `runtime/test_custom_kernel.py::test_stage_then_reduce` | weak axes outside a buffered value stay weak | `stage_then_reduce_globals`, `stage_outside_an_output_globals` |
| tinygrad: `runtime/test_custom_kernel.py` `test_group_reduce_split_range`, `test_nested_group_reduce`, `test_reg_stage_then_reduce`, `test_reg_placeholder_then_reduce`, the gated and unshard tests | lowering of kernels that ask for no optimisation | dropped here: the expander, local buffers and control flow (L4, Codegen) |
| tinygrad: `null/test_linearizer.py::TestLinearizerRewrite::test_kernel_info` | no optimisation when none is asked; a kernel keeps its name | `PR › apply_opts › applies nothing to a kernel that asks for no optimisation`; `› keeps a kernel's name other than test` |
| tinygrad: `runtime/test_linearizer.py`, `null/test_linearizer.py`, `runtime/test_opt_gemm.py`, `null/test_gen_float4.py`, `null/test_uops_stats.py` (the gemm estimates) | kernels optimised to test later passes | dropped here: those passes' sections (Coalesce, Linearizer, Codegen, Renderer's estimates) |
| tinygrad: `codegen/opt/postrange.py` `apply_opt` checks (no test) | each check's boundary | `split_axis_negative`, `split_axis_past_end`, `split_last_axis`, `padto_axis_past_end`, `swap_axis_past_end`, `split_amount_one`, `split_amount_negative`, `local_without_locals`, `unroll_over_32`/`unroll_32`, `upcast_over_16`/`upcast_16`, `upcast_reduce`, `unroll_global`, `split_not_dividing`, `group_over_shared_memory`/`group_at_shared_memory`, `local_after_group_over_shared_memory`, `unroll_without_reduce`, `padto_upcast_axis`, `padto_quadruple`/`padto_under_quadruple`, `padto_symbolic_axis`, `split_symbolic_axis`, `padto_warp_axis`, `swap_not_global`, `swap_on_cpu`, `tc_on_cpu`, `tc_not_first`, `tc_negative_axis`, `tc_select_*`, `tc_opt_out_of_range`, `tc_use_tc_*`, `tc_without_reduce`, `tc_on_max`, `tc_axis_out_of_choices` |
| tinygrad: `codegen/opt/postrange.py` `split_targets`, `Scheduler.copy`, `shift_to`, `get_optimized_ast`, `apply_opts` (no test) | | `PR › split_targets`, `PR › Scheduler`, `PR › shift_to`, `PR › apply_opts`; a split by 1 stalls tinygrad's rewrite, and raises up front here: `PR › shift_to › raises Invalid_argument on an amount of 1` |
| tinygrad: `codegen/opt/postrange.py` `apply_opts` under BEAM | the search, when asked for | `apply_opts` takes the search as `~beam`, `PR › apply_opts › searches with beam instead, when given` |
| tinygrad: `codegen/opt/postrange.py` `Scheduler.apply_opt` the DSP upcast cap | | dropped: DSP is excluded (README) |
| tinygrad: `postrange.py` `Scheduler.apply_opt` a shared-memory check whose symbolic size cannot be decided raises `ValueError` | | `group_maybe_beyond_symbolic_shared_memory`, refused with `Invalid_argument`; `group_within_symbolic_shared_memory` fits |

## Heuristic

The suite is `Tolk.Heuristic` (`codegen/opt/heuristic/`), written `H`
below. `cases.golden` holds 173 cases: 37 real kernels on the CPU, Metal,
CUDA sm_89 and AMD gfx1100 renderers, the matrix multiplications under `TC=0`,
`TC=2`, `TC_MIN_GLOBALS`, `TC_OPT` and `TC_SELECT`, and the matrix-vector
layout under `MV` and `MV_*`, with the optimisations that
`hand_coded_optimizations` chose (`H › hand_coded_optimizations › the
table's optimisations are the optimised kernel's`). The graph golden named
after a case is what `apply_opts` returns (`› optimises each recorded case as
its golden states`). The writes law is Postrange's.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `codegen/opt/heuristic.py` (no test targets it) | tensor cores, then matrix-vector, grouping, masked upcasts, upcasts, unrolls, the default upcast and locals | `H › hand_coded_optimizations › optimises each recorded case as its golden states` (every row); the branches by kernel: tensor cores `matmul_half_*`, `batched_matmul_half_*`, `conv_half_*_tc_opt_1`, `matmul_half_ragged_*_tc_opt_2`, and their splits while 16384 threads' workgroups remain (D175) `matmul_half_1024_*`, `matmul_half_512_*`, `matmul_half_256_*`, `attention_values_*`, with the count unknown `matmul_half_variable_*`; matrix-vector `vecmat_*`, and no match for an operand that is no load (`vecmat_of_exp_*`) or a global axis that 16 does not divide (`vecmat_1000_*`); grouping `sum_*`, `sum_rows_*`, `max_rows_*`, and the first reduce axis refused, the next taken, `sum_two_axes_*`; masked upcasts `stack_*`, `pad_*`, at their bounds of 7 (`stack_7_*`, `stack_8_*`) and 49 (`pad_7x7_*`, `pad_7x8_*`); upcasts `matmul_*`, `conv_*`, `cumsum_*`; unrolls `sum_17_*`, `sum_100_*`, `sum_3x3_*`, `conv_*`, and no second one after 3 when the next is 5 (`sum_5_by_3_*`); locals `add_broadcast_*`, `transpose_*`, `outer_add_*` (an axis made wholly local shifts the next) |
| D479: `codegen/opt/heuristic.py` grouping at most 2048 outputs | past 2048 outputs, a GPU kernel groups where its outputs are fewer than the renderer's `stream_threads`, each of its reduces sums at least 256 values an output and it is not a contraction | `H › past 2048 outputs` (6 tests): `sum_rows_long_{metal,cuda,amd}`, `sum_rows_16384_{cuda,amd}` and `sum_rows_eight_*` (eight sums of 1024 in one kernel) group, `sum_rows_short_*`, `sum_rows_240_*`, `sum_rows_pair_*` (two sums of 32 in one kernel), `sum_rows_16384_metal` and `matmul_long_{cuda,amd}` do not; their rows of `cases.tolk` |
| D486: `codegen/opt/heuristic.py` local splits in ascending axis order | outside a blocked contraction, the local splits apply innermost axis first, so `lidx0` runs along the output's unit stride | `H › hand_coded_optimizations › optimises each recorded case as its golden states` on 35 rows of `cases.tolk` and their graph `.tolk` files headed D486: `add_broadcast_*`, `transpose_*`, `outer_add_*`, `pad_7x8_*`, `softmax_*`, `paired_products_*`, `tangent_products_*`, `matmul_half_*_no_tc` and `matmul_half_metal_tc_select_2` on Metal, CUDA and AMD, and `matmul_1000_*`, `matmul_48_*`, `scores_masked_*`, `scores_masked_1536_*` and `conv_*` on CUDA and AMD; `CG › recorded kernels › softmax`, `rmsnorm`, `layernorm`, `transpose`, `outer`, `flip`, `triu`, `pad`, `reduce_expand`, `max_pool`, `custom_eye`, `conv`, `conv_big` and `matmul_half_no_tc` on Metal, CUDA and HIP; `CG › consecutive lid.x threads of a map over two local axes store one run after another` (every recorded GPU map whose workgroup spans two axes) |
| D493: `codegen/opt/heuristic.py` the unroll of a last reduce of at most 32, on the core path | a decoded operand's core whose sum runs another reduce beside its `K` takes `K` whole where it holds at most 32 values | `H › tensor cores › a partial form's trip takes its block whole` (sm_89, sm_80, gfx1100, Apple9); the `q8_0_partial_{metal,cuda,amd}` rows of `cases.tolk` and their graph `.tolk` files headed D493 |
| D495: `codegen/opt/heuristic.py` the upcast loop's buffer of stride 0 on an axis, every buffer | on a GPU, in a kernel that reduces, only a store or a load whose index reads a reduce range offers an axis it does not read, so a bias after a product makes no batch or head reused | `H › a contraction in registers › a bias the batches do not read leaves a batched product's optimisations as without it` (`two_batches_768` and `batched_768` on CUDA, AMD and sm_89); the `batched_768_biased_*`, `scores_biased_*` and `scores_biased_first_*` rows of `cases.tolk` on CUDA and AMD and their graph `.tolk` files headed D495 |
| tinygrad: `USE_TC`, `TC_OPT`, `TC_SELECT`, `TC_MIN_GLOBALS`, `ALLOW_TF32` | | `matmul_half_<renderer>_no_tc`, `_tc_shape`, `_tc_min_globals` (N upcast skipped), `_tc_min_globals_1` (taken), `_tc_select_2`, `conv_half_<renderer>_tc_opt_1`, `matmul_half_ragged_<renderer>_tc_opt_2`, `matmul_cuda_tf32` |
| tinygrad: `hand_coded_optimizations` makes a copy | the scheduler it is given is left as it was | `H › hand_coded_optimizations › leaves the scheduler it is given as it was` (every kernel) |
| tinygrad: `MV`, `MV_BLOCKSIZE`, `MV_THREADS_PER_ROW`, `MV_ROWS_PER_THREAD` | the layout off, sizes of 1 skipped, all sizes 1 | their defaults, `vecmat_*`; bound per case through `Setting.context`: `vecmat_<renderer>_mv_0`, `_mv_block_rows_1`, `_mv_sizes_1` |
| tinygrad: the `IMAGE`, `QCOM` and `DSP` branches | | dropped: images, QCOM and DSP are excluded (README) |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_partial_sum_in_accumulator` | the heuristic's tiling after a tensor core | `matmul_half_*` (the tiling); where the partial sums accumulate is the expander's (L4, Codegen) |

## Search

The suite is `Tolk.Search` (`codegen/opt/search/`), written `S` below,
with `Tolk.Search on the host` (`test_search_exec.ml`), written
`SH`. `actions.golden` is the table of actions and `actions_padto.golden` the
table under `BEAM_PADTO=1 TC=2`. `candidates.golden` holds the
positions of the actions `get_kernel_actions` applies for 14 kernels on the Clang, Metal,
CUDA sm_89 and HIP gfx1100 renderers (`S › get_kernel_actions › makes the candidates its golden states › candidates.golden`, 54 rows).
`searches.golden` holds what `beam_search` chooses, and how many times it
measures, for 14 searches under a measurement that computes each program's time
from its optimisations and its launch, compiled with no compiler (`S ›
beam_search times › chooses as its golden states, measuring as often ›
searches.golden`). The tests of `actions_padto.golden` and
`searches_environment.golden` bind the settings the generator records them
under (`BEAM_PADTO`, `TC`, `BEAM_STRICT_MODE`, `BEAM_UOPS_MAX`) with
`Setting.context`.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `runtime/test_search.py::TestSearch::test_beam_symbolic_kernel` | a beam search of a symbolic kernel on the CPU applies optimisations | `SH › a searched kernel computes what its unoptimised kernel computes` (through `Codegen.to_program ~beam`, linked and timed by `Tolk_engine.link_call` and `Tolk_engine.time`); the same kernel's candidates, `candidates.golden` `symbolic` |
| tinygrad: `codegen/opt/search.py` `actions` | the table, in order; `BEAM_PADTO`, `TC`; `TC_OPT` at its search default, `2` | `S › actions › lists the optimisations its golden states, in order`; `› under BEAM_PADTO and TC=2, lists the optimisations its golden states, pads included`; `› asks for the tensor cores' levels whatever TC_OPT` |
| tinygrad: `codegen/opt/search.py` `get_kernel_actions` | actions out of range, a whole-axis split by its size, `BEAM_UPCAST_MAX`, `BEAM_LOCAL_MAX`, a tensor core's lanes, `max_up`, `include_0` | `candidates.golden` (every row, `max_up` rows `add clang 4`, `matmul_half metal 16`; the suite numbers each candidate's action by its position from 1, after the kernel's 0); `S › get_kernel_actions › leaves out the candidates of more upcast lanes than max_up`, `› leaves out the candidates of more warp and local threads than BEAM_LOCAL_MAX`, and four more laws |
| tinygrad: `extra/optimization/test_beam_search.py::TestBeamSearch::test_reduce_upcast_actions`, `test_reduce_upcast_budget`, `test_max_up` | an output axis upcasts by at most 16 and a reduce axis by at most 32, within one budget of `max_up` lanes | `candidates.golden` (rows `sum_rows clang 32`, `sum_rows clang 4`) |
| tinygrad: `codegen/opt/search.py` `beam_search` | rounds, the beam of width `amt`, `BEAM_MIN_PROGRESS`, the fastest kept at the end, the kernel never timed, binaries timed once, measurements that fail | `searches.golden` (every row); `S › beam_search times › chooses the fastest program it measured, at steady times` (law); `› goes on while the fastest gains BEAM_MIN_PROGRESS or more`, `› keeps the beam's first when the fastest gains nothing`, `› ends when the fastest takes less than BEAM_MIN_PROGRESS`, `› keeps the fastest alone when it gains less than BEAM_MIN_PROGRESS`, `› never times the kernel it starts from`; `S › beam_search links › raises what its timing raises but Failure, from`, `› drops a program whose timing raises Failure, and keeps its kernel when it times none, from`; `S › beam_search links › links each binary it times once, before its samples` (law) |
| tinygrad: `codegen/opt/search.py` `_time_program`, `get_test_global_size` | three measurements, stopping early above three times the best; launches of more than 65536 workgroups halved from the last size above 16, times scaled | `S › beam_search times › samples a candidate three times when its least is three times the beam's first's`, `› samples a candidate once when its first sample exceeds three times the beam's first's`, `› samples a candidate's first timing until its least exceeds three times the beam's first's, three times at most` (law); `S › beam_search measures on fewer workgroups` (7 tests; `add_3d` pins the last size above 16, `add_large` a launch of exactly 65536); the `measurements` column of `searches.golden` |
| tinygrad: `codegen/opt/search.py` `beam_search`'s arguments | storage made for a search (`UOp.new_buffer`), a constant for each positional scalar, `0` in an unused slot | the caller places storage, as `Tolk_engine.slots` of a linked schedule: `EN › timing › run takes the slots of a linked schedule`, `› a program whose buffers skip a slot links and runs on its slots`, `› a time allocates and loads nothing`; `S › beam_search links › passes the integer 0 in a slot no parameter takes, before the last`, `› passes a positional scalar that only a host program's launch reads`, `› binds a positional size in its call and launch` |
| tinygrad: `codegen/opt/search.py` `_try_compile` | the kernel named `test`, storage on the renderer's device, `BEAM_UOPS_MAX`, failures dropped, `BEAM_STRICT_MODE`, `DEBUG>=4` | `S › beam_search links › compiles each candidate as a kernel named test`, `› a candidate's call names its renderer's device on its storage`; `S › beam_search compiles › drops a candidate its compiler rejects`, `› drops a candidate whose compilation raises Failure`, `› compiles and times no candidate of BEAM_UOPS_MAX instructions or more`, `› compiles every candidate when BEAM_UOPS_MAX is 0 or less`, `› under BEAM_STRICT_MODE, raises what a compilation raises but Failure`, `› under BEAM_STRICT_MODE, drops a candidate whose compilation raises Failure`; `S › beam_search prints › a compilation's failure under DEBUG=4` |
| tinygrad: `codegen/opt/search.py` `BEAM_TIMEOUT_SEC`, `BEAM_DEV_TIMEOUT` | a compilation interrupted by an alarm, a run's time limit | dropped: a search times no compilation (D124), and a run's limit is the timing's, excluded (README) |
| tinygrad: `codegen/opt/search.py` `diskcache_get`, `diskcache_put`, `IGNORE_BEAM_CACHE`, `CACHELEVEL` | a kept search measures nothing and reapplies what it kept | `S › beam_search keeps its choice › a search kept compiles, links and times nothing`, `› a search kept is measured again under IGNORE_BEAM_CACHE`, `› a search kept keeps an optimisation of each kind, as` |
| tinygrad: `codegen/opt/search.py` `DEBUG>=2`, `BEAM_DEBUG`, `BEAM_LOG_SURPASS_MAX` | progress, the kernel, failures and the choice; kernels dropped for their lanes and instructions | `S › beam_search prints › its progress under DEBUG=2`, `› nothing by default`, `› more under BEAM_DEBUG`; `S › get_kernel_actions › reports the candidates it leaves out under BEAM_LOG_SURPASS_MAX`; the kernel prints as a graph, since `pyrender` is excluded (README) |
| tinygrad: `codegen/opt/search.py` `get_worker_pool`, `imap_unordered` | candidates compiled in parallel and timed as their compilations end | `WK › streaming › iter f g l applies g x (f x) to each element once, in l's order on one domain`, `› applies g to an element while f applies to later ones, under`; the search suite searches on one domain, tinygrad's order without a pool, which its goldens record |
| tinygrad: `codegen/opt/search.py` the compute filter (1000 times the fewest operations) | a candidate whose estimated operations exceed a thousand times the fewest of its round so far is not timed | `S › beam_search times › chooses as its golden states, measuring as often › searches_environment.golden` (`transpose_33` on Metal: the copies have no arithmetic, and each pad adds a selection per element), `› times no candidate of more than 1000 times the fewest operations of its round so far`; the covers of `› after a round, times the beam's first and its fastest again in turn, …` and `› samples a candidate's first timing until …` (`transpose_33` on the host under `BEAM_PADTO`) |

## Codegen

The suite (`test/codegen/codegen`, `CG` below) compiles the kernels of
`kernels.golden` for Clang, Metal, CUDA and HIP, each as a row of
`cases.golden` named `<case>_<target>`, and compares each stage with tinygrad's
(a `.tolk` where a divergence applies): `recorded kernels ›
full_rewrite_to_sink lowers each recorded kernel as its golden states`,
`recorded kernels › to_program makes each recorded kernel's instructions,
argument and estimates as its golden states`, `recorded kernels › to_program
writes each recorded kernel's source as its golden states` and `recorded
kernels › an optimisation that does not apply raises Invalid_argument with
its reason`. A row `CG › recorded kernels › <case>` below stands for those
tests on every target of the case; every row runs.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_load_dedup` | an upcast loads each element once | `CG › the programs of recorded kernels › load_dedup_upcast: loads each element at most once` |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_reduce_upcast` | an upcast and unrolled convolution keeps no accumulator | `CG › the programs of recorded kernels › reduce_upcast_unroll: keeps no accumulator and stores once` |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_stack_select_folds_into_index` | a stack read through a shrink selects its element through no division or remainder | `CG › the programs of recorded kernels › stack_select_noopt: selects a stack's element through no division or remainder` |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_const_table_even_index` | a constant table read at an even index never selects its odd entry, so its store is 0 | dropped: a gather from a constant tensor to the `NULL` device, built from `Tensor`; the selection tree it reaches is the one `stack_select_noopt` checks |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_zero_fold` | stacking two values computes nothing | `CG › the programs of recorded kernels › zero_fold_upcast: stacks two values without arithmetic` |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_sum_acc_dtype` | the accumulator of a sum of bools, shorts, halves and bfloat16s | `CG › the programs of recorded kernels › sum_acc_bool`, `sum_acc_short`, `sum_acc_half`, `sum_acc_bf16` |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_arg_acc_dtype` | the accumulator a sum, a matmul, an einsum and a convolution ask for | `CG › the programs of recorded kernels › matmul_acc_half: accumulates in the half it asks for`; the sums of halves and bfloat16s above; the einsum and the convolution reduce as the matmul does (`Tensor` surface, the frontend is nx) |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_sum_collapse` | a sum of a broadcast collapses | dropped here: the scheduled kernel is Rangeify's section |
| tinygrad: `null/test_linearizer.py::TestLinearizerRenderers::test_upcast_with_locals_cpu` | | dropped: an expected failure in tinygrad |
| tinygrad: `null/test_linearizer.py::TestLinearizerRenderers::test_upcast_with_locals` | a local store of four lanes, then a global store of one float | `CG › the programs of recorded kernels › upcast_with_locals_opts: ...` on Metal, CUDA and HIP (tinygrad's is AMD's LLVM renderer, which is excluded) |
| tinygrad: `null/test_linearizer.py::TestLinearizerRewrite::test_reduction` | an optimised program compiles; an upcast reduction leaves no reduction and weak loops | `CG › recorded kernels › rewrite_reduction_opts`, `arange_upcast` |
| tinygrad: `null/test_linearizer.py::TestLinearizerRewrite::test_kernel_info` | an empty list applies no optimisation; a kernel keeps its name | `CG › the programs of recorded kernels › a kernel that lists no optimisation is compiled without any`, `a kernel named by its argument keeps its name` |
| tinygrad: `null/test_linearizer.py::TestLinearizerRewrite::test_dependent_loop_bound` | a loop bounded by a load closes after its stores | `CG › the programs of recorded kernels › dependent_loop_bound: closes each loop after its stores, inner first` |
| tinygrad: `null/test_linearizer_failures.py::TestLinearizerFailures::test_fail_1` | a kernel that once failed compiles | `CG › recorded kernels › linearizer_fail_1` |
| tinygrad: `runtime/test_linearizer_dumb.py::TestLinearizerFailure::test_failure_beam_mnist` | | `CG › recorded kernels › failure_beam_mnist` (Metal, CUDA, HIP) |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_arg_dedup`, `test_load_removed`, `test_assign_fold` | realized buffers and values | dropped: realizing and running (the engine, L7) |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_cast_back_and_there` | | dropped: skipped or an expected failure in tinygrad |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_two_nested_range` | a broadcast sum collapses to one loop | `CG › the programs of recorded kernels › two_nested_range`, `three_nested_range`, `range_outer_op_before_phi_nested_range` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_default_global_reversed` | the last axis launches first | `CG › the programs of recorded kernels › default_global_reversed: launches the last axis first` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_where_fold` | the select of an assignment folds away | `CG › the programs of recorded kernels › where_fold: ...`; its values: `CG › values › on the host, a program writes what its kernel writes › where_fold` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_phi_simplification` | an arange keeps no accumulator | `CG › the programs of recorded kernels › phi_arange_float`, `phi_arange_negative`, `phi_arange_255` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_two_grouped_stores_local` | two grouped reductions, a barrier each | `CG › the programs of recorded kernels › two_grouped_stores_local: puts a barrier after each local store` |
| tinygrad: `runtime/test_linearizer.py::TestLinearizer::test_late_bias_load`, `test_two_nested_range_alt_indexing`, `test_range_outer_op_before_phi`, `test_simple_unroll_no_between_phi_dependencies`, `test_grouped_store_locals_and_globals` | | Linearizer's and Coalesce's sections |
| tinygrad: `runtime/test_kernel_opts.py`, `runtime/test_tensor_cores.py` | optimisations and tensor cores | Postrange's section; the lowered programs: `CG › recorded kernels › matmul_tc`, `matmul_tc_unroll` (Metal), `matmul_half` (the heuristic's tensor cores), `matmul_half_tc_shaped` (`TC=2`), `matmul_half_no_tc` (`TC=0`), `matmul_local`, `sum_group`, `max_group` |
| tinygrad: `runtime/test_tensor_cores.py::test_tensor_cores_unroll_phi`, `test_tensor_cores_unroll_casted_phi_with_children`, `test_tensor_cores_partial_sum_in_accumulator` | where the accumulator of an unrolled tensor core lives | `CG › recorded kernels › matmul_tc_unroll` (Metal), `matmul_half` |
| tinygrad: `null/test_gen_float4.py` | | Coalesce's section |
| tinygrad: `null/test_renderer_failures.py` | | Cstyle's section |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_arange`, `test_eye`, `test_slice_sum`, `test_simple_qkv` | custom kernels compile | `CG › recorded kernels › custom_gemm`, `custom_arange`, `custom_eye`, `custom_sum`, `flip_contract`, `slice_sum`, `simple_qkv`, `sharded_custom_add` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_group_reduce_split_range`, `test_nested_group_reduce`, `test_local_reduce`, `test_stage_then_reduce`, `test_stage_in_thread_range`, `test_reg_stage_then_reduce`, `test_reg_placeholder_then_reduce`, `test_split_range_id_free_of_loop` | the expander, local buffers and control flow of kernels that ask for no optimisation, a local buffer staged under a thread index taking a row per thread | `CG › recorded kernels › group_reduce_split_range`, `nested_group_reduce`, `local_reduce`, `warp_reduce`, `stage_then_reduce`, `stage_in_thread_range`, `reg_stage_then_reduce`, `reg_placeholder_then_reduce`, `split_range_id_free_of_loop` |
| tinygrad: `runtime/test_call.py::TestCallInKernel::test_nested_call`, `test_call_loop_mini`, `test_call_with_gated_store`, `test_uopfunc`, `test_call_body_range_is_not_ours` | a kernel calls sinks, nested, in a loop, with a gated store, two bodies of one name, and a body whose loop is the node of one of the kernel's | `CG › calls in a kernel › a nested call runs its body twice through registers`, `› a call in a loop runs once per element`, `› a call's gated store writes where its gate holds`, `› bodies of one name traced apart are two functions`, `› a loop of a call's body is not the kernel's, though the same node`; the kernel's variables and storage numbered apart from its bodies' are `› a kernel's variables take the slots after its own parameters, not its calls' bodies'` and `› a kernel numbers the storage it makes after its own, not its calls' bodies'`; the bodies are built with their parameters, as `uopfunc` builds them (README) |
| tinygrad: `runtime/test_call.py::TestCallInKernel::test_call_scalar_arg` | a loop's index passed to a body as a scalar | `CG › calls in a kernel › a call passes a scalar argument to its body` |
| tinygrad: `runtime/test_call.py::TestCallInKernel::test_nested_call_captured_scalar` | a call in a custom kernel closes over a bound variable | `custom_kernel_captured_scalar`, `Tolk.Schedule`'s recorded schedule and linear; `EN › link and run › custom kernels with variables › a call in a custom kernel that closes over a bound variable reads it` |
| tinygrad: `runtime/test_call.py::TestCallInKernel::test_linker` | a body compiled apart and linked at load | dropped: tolk inlines every body (D174) |
| tinygrad: `runtime/test_call.py::TestCallInKernel::test_call_loop_mini_opts`, `test_call_loop_split`, `test_call_loop_pad` | a call in a kernel the heuristic optimises, and an upcast and a pad of the axis its arguments read: the first two expected failures in tinygrad (D265), the pad refused | `CG › calls in a kernel › a call in an optimised kernel runs once per element`; `Postrange › axes a call or custom code reads › apply_opt refuses an upcast of an axis its sources read, leaving the kernel as it was`, `› apply_opt refuses a pad of an axis its sources read` (the call's rows) |
| tinygrad: `runtime/test_call.py::TestCallInKernel::test_copy_offset_slices`, `runtime/test_function.py::TestFunction::test_offset_slice` | a body's vector access of a view one element past its storage's start | dropped: execution on a device. A Clang vector on the CPU device is aligned to its element, `Tolk.Cstyle › render › writes each recorded kernel as its golden states` (each `clang_*` source's types); an access past a boundary is D54's, `Tolk.Coalesce › memory_coalescing › phase` |
| tinygrad: `codegen/__init__.py` `lower_call`, `pm_lower_calls`; `renderer/cstyle.py` `param_type` | a body is lowered alone, linearized into a named function, called once per call; a volatile parameter stays volatile | `CG › calls in a kernel › one body called twice is one function`, `› a volatile parameter of a body is volatile in its function`, `› a call of a sink without a name is refused` |
| tinygrad: `runtime/test_custom_kernel.py` (the other tests) | calling, sharding and differentiating custom kernels | dropped: `Tensor.custom_kernel` and execution (Schedule, the engine); the frontend is nx |
| tinygrad: `null/test_uop_graph.py::TestUOpGraph::test_devectorize_derives_lane_dtype`, `test_devectorize_zero_sized_scalar_expand` | `do_devectorize` and `devectorizer2` on hand-built nodes | dropped: the devectorizer is internal to `Codegen`; every lowering runs it (`CG › recorded kernels`) |
| tinygrad: `null/test_uop_graph.py::TestReduceCollapse::test_reduce_shapeless_const_unroll` | no reduction survives lowering; `3 × 4` is `12` | `CG › the programs of recorded kernels › reduce_shapeless_const_unroll: folds the sum of a constant over an unroll` |
| tinygrad: `null/test_uop_graph.py::TestReduceCollapse::test_multi_range_reduce_add` | | Simplify's section (`pm_reduce_collapse`) |
| tinygrad: `null/test_graph_rewrite.py::TestEdgeCasesAndSpecialOperations::test_full_graph_rewrite_transcendental_edge_cases` | | `CG › full_rewrite_to_sink folds whole graphs › log2 of -1 is NaN and the reciprocal of 0 is infinity` |
| tinygrad: `null/test_graph_rewrite.py::TestGEPAndVectorizeRewrite` (3 tests) | lanes of a vector of constants | `CG › full_rewrite_to_sink folds whole graphs › a lane of a vector is the lane's value`, `a vector of lanes is the vector of their values`, `a vector of every lane of a vector is the vector` |
| tinygrad: `null/test_graph_rewrite.py::TestModuloAndDivisionFolding::test_graph_rewrite_div_folding_bug` | | `CG › full_rewrite_to_sink folds whole graphs › a comparison of lanes keeps the lanes apart` |
| tinygrad: `null/test_const_folding.py::TestBitcastConstFolding::test_vec_bitcast` | | `CG › full_rewrite_to_sink folds whole graphs › a bitcast of constants folds lane by lane`, `a cast of constants folds lane by lane` |
| tinygrad: `null/test_uops.py::TestGatedStoreRewrite::test_tiny_gate_store`, `test_gate_some_stores` | a gated store is the one store inside an if | `CG › gated stores › a store gated by its index is the one store inside an if`, `an ungated store beside it stays out of the if` |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_division_power_of_two`, `test_floormod_power_of_two`, `test_max_keeps_bound_for_idiv`, `test_floordiv_power_of_two`, `test_unsigned_floordiv_is_cdiv`, `test_fast_idiv_and_mod`, `test_fast_idiv_nonpositive_divisor`, `test_fast_idiv_cmod_kept_when_idiv_declines`, `test_fast_idiv_bounded_numerator_zero`, `test_fast_idiv_remove_powers_of_two`, `test_disable_fast_idiv` | | `CG › divisions` (one test each, in order); `test_max_keeps_bound_for_idiv`'s renderer is Clang's operations without `MAX`, as `CStyleLanguage`'s lack it, and its dividend `max x 0 + 1` wraps at the greatest int (D24), so `a maximum proves its dividend positive before it is decomposed` divides `max x 0`, and `a dividend that can wrap keeps the correction of a floor division` pins the difference |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_fast_idiv_overflow` | | dropped: an expected failure in tinygrad |
| tinygrad: `null/test_uops.py::TestMemoryCoalescing`, `TestLowerIndexDtype` | | Coalesce's and Uop_weak's sections |
| tinygrad: `null/test_simplify_valid_idx.py::TestRangeShrink` (9 tests, `test_range_shrink_ignores_ungated_read` among them) | the ranges left after lowering | `CG › range shrinking` (one test each); the pass alone is Simplify's section |
| tinygrad: `null/test_simplify_valid_idx.py::TestImageSimplification::test_drop_gate_committed_in_the_index_pass` | | dropped: images are excluded |
| tinygrad: `null/test_dtype_weak.py::TestNoRedundantWide` (2 tests) | 64 bits only where the bounds need them | `CG › the programs of recorded kernels › long: computes a long in 64 bits`, `fancy_index: indexes without 64-bit arithmetic` |
| tinygrad: `null/test_arange.py::TestArange::test_cat_complexity`, `test_tri_complexity` | an arange and a mask cost few operations | `CG › the programs of recorded kernels › cat: concatenates in 20 operations an element`, `triu_noopt: masks in 4 operations an element` |
| tinygrad: `null/test_arange.py::TestArange::test_symbolic_complexity` | an arange cut to a variable size costs few operations | `CG › an arange cut to a variable size and added to a scalar costs at most 20 operations an element` |
| tinygrad: `codegen/__init__.py` `do_number_param`, `pm_number_params` | variables take the slots past the parameters', one per name; one parameter per name: D470 | `CG › programs › variables of one name are one parameter, past the parameters`; `CG › the lowered recorded kernels › numbered_variables: numbers variables after the buffers, a slot each`; a split's bounds: D80 |
| tinygrad: `codegen/__init__.py` `pm_wmma_add` | the running sum replaces a zero tensor-core accumulator; a sum keeps its value, apart from a zero's sign | narrowed (D260), the fold at the reduce: `CG › tensor-core accumulators › the running sum replaces a zero accumulator` (each target's tensor cores, one or two steps of K a trip); `CG › tensor cores on CUDA › a float16 or bfloat16 product of 1 to 4 tiles a side, summed in float32 from 0, is the exact product`; `CG › tensor cores on CUDA › a product summed in float32 has the same bits whether the core takes one or two steps of K a trip`; the lowered tensor cores: `CG › recorded kernels › matmul_tc`, `matmul_half`, `matmul_tc_unroll`, `attention` |
| tinygrad: `codegen/__init__.py` `beam` | a kernel asking for a beam search of width `w` is searched with `beam w` | `CG › beam search` (every test) |
| tinygrad: `codegen/__init__.py` `to_program_cache`, `engine/worker.py` | programs are kept per kernel, renderer and settings; workers share them | `CG › programs are kept` (every test) |
| tinygrad: `codegen/__init__.py` `do_to_program`, `pm_to_program` | a program resumes from a sink or a sink and its instructions | narrowed (D116): `CG › linearize and compile › compile completes linearize into the program to_program makes`, `› compile refuses what linearize does not make`, `› to_program refuses a program` |
| tinygrad: `codegen/__init__.py` `do_to_program` (`Estimates.from_uops`, `ignore_indexing`) | estimates leave index arithmetic out | `CG › programs › the estimates count the instructions, leaving out index arithmetic` |
| tinygrad: `codegen/__init__.py` `do_linearize`, `do_render`, `do_compile` (`DEBUG`) | diagnostics | `CG › the setting DEBUG` (every test), `CG › the specification › with DBGTV set, a lowered graph that breaks the specification is printed` |
| tinygrad: `codegen/__init__.py` `line_rewrite` | | `CG › line_rewrite` (every test) |
| tinygrad: `codegen/__init__.py` (emulated narrow floats, D9) | an emulated float8 program computes IEEE conversions | `CG › recorded kernels › an emulated float8 program's argument is as its golden states`; `CG › values › on the host, a program writes what its kernel writes › fp8` |
| tinygrad: `runtime/test_effect.py::TestEffectRetention::test_store_behind_value_after_kept` | a constant ordered after a store, as an index or a loop's bound, keeps the store | `CG › stores ordered before others › a store a constant index waits on is kept`, `› a store a loop's constant bound waits on is kept` |
| tinygrad: `runtime/test_effect.py::TestEffectRetention::test_deleted_store_keeps_deps` | a store that folds away, of a load of its own element or through an invalid index or value, keeps the stores it waits on | `CG › stores ordered before others › a store that folds away keeps the stores it waits on` (4 rows); `Tolk.Shape › symbolic_simple › invalid values › a store to an invalid index does nothing after its sources` |

## Cstyle

The suite is `Tolk.Cstyle` (`renderer/cstyle/`), written `CS` below.
`kernels.golden` holds 255 linearized kernels, each an `Ops.LINEAR` named after
its case: real `Tensor` programs linearized as `to_program` linearizes them for
each target (Clang `x86_64,x86-64`, Metal `Apple9`, CUDA `sm_89`, HIP
`gfx1100`, and `gfx1201`, `gfx942` and `gfx950` for their float8, bfloat16 and
tensor cores), and hand-built kernels rendered as they are. `cases.golden`
gives each case's target and setting, and `<case>.golden` is its source, byte
for byte. `EXPAND_SSA` is read once per process, so the cases rendered under
it run in a process of their own. `rewrite_inputs.golden`,
`rewrites.golden` and `rewritten.golden` hold each target's `extra_matcher`
applied to 25 graphs; `declarations.golden` what each renderer declares for 24
targets; `written.golden` how each writes its native operations. A kernel with an operation D17 narrows has a second kernel
recorded, the same with a cast after each such operation, and its golden is
tinygrad's source for that kernel, which tolk writes for the kernel without them (D17). Execution runs on the host through the
engine (`support/run.ml`), which compiles each kernel with rig's host entry
(D28).

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `renderer/cstyle.py` `CStyleLanguage`, `ClangRenderer`, `MetalRenderer`, `CUDARenderer`, `HIPRenderer` (no test of the source) | the source of each kind of kernel: every data type each language has, vectors, tensor cores, gated loads and stores, hardware indices, barriers and shared memory, the transcendental decompositions, infinities and NaNs, constants, casts and bitcasts, variables, custom code, calls, constant tables, loops without a trip count, nontemporal loads, volatile parameters | `CS › render › writes each recorded kernel as its golden states` (331 goldens) |
| tinygrad: `renderer/cstyle.py` `getenv("EXPAND_SSA")` | every value a local variable | `CS › render › under EXPAND_SSA=1 writes each recorded kernel as its golden states` (`clang_add`, `clang_matmul_upcasted`, `cuda_matmul_locals`) |
| tinygrad: `renderer/cstyle.py` each `extra_matcher` | bfloat16 and float8 arithmetic through float, manual bfloat16 conversions (not on gfx950), double to half through float on Clang, Metal's bfloat16 transcendentals, CUDA's float8 to float8 conversions, HIP's float8 tensor-core operands as ulongs | `CS › extra_matcher › rewrites each recorded input as its golden states › rewrites.golden` (25 inputs, each for the 7 targets) |
| tinygrad: `renderer/cstyle.py` class attributes and `supported_dtypes` | launch limits, shared memory, tensor cores, native operations, data types, compiler cache key, per architecture | `CS › declarations › each target declares its golden's values › <field> › declarations.golden` (24 targets, 11 fields); `CS › declarations › simd_threads and local_threads_max are each target's` |
| tinygrad: `renderer/cstyle.py` each `code_for_op` | how each native operation is written, per data type | `CS › code_for_op › written.golden` (405 rows); law `CS › code_for_op › render writes each native operation as code_for_op does` |
| tinygrad: `renderer/cstyle.py` `MetalRenderer.__init__`, `CUDARenderer.__init__`, `CUDARenderer.supported_dtypes`, `HIPRenderer.__init__`, `ClangCompiler.__init__` | the architecture chooses tensor cores and data types, and a malformed one is refused | `CS › declarations`; `CS › clang › raises Invalid_argument on an architecture it cannot read` (5 cases), `CS › metal › raises Invalid_argument on an Apple family that is no integer` (2), `CS › cuda › raises Invalid_argument on an architecture without a capability` (3), `CS › without_compiler › raises Invalid_argument on a target of another renderer` |
| tinygrad: `renderer/cstyle.py` `base_rewrite` `f.arg.name.format(...)` | code in the target's language, a call of a `fmt` custom function, is a `str.format` string | `CS › render › writes custom code as str.format fills it` (5 cases); `raises Invalid_argument naming custom code str.format refuses` (5 cases: an unmatched `{`, a single `}`, an index or a name that names no operand) |
| tinygrad: `renderer/cstyle.py` `CStyleLanguage._render` `assert l is not None`, `CUDARenderer.render_kernel`, `HIPRenderer.render_kernel` (the `KeyError` and `IndexError` of a node the target cannot write) | an operation the target lacks, a tensor core product of a type without a core, a float8 conversion on a GPU without float8, are refused | `CS › render › raises Invalid_argument on an operation the target lacks` (4 renderers); `raises Invalid_argument on a kernel of another target it cannot write` (2 cases) |
| tinygrad: `renderer/cstyle.py` `_render` | rendering is a function of the kernel alone | `CS › render › keeps no state from one kernel to the next`; `CS › cuda › writes the same source for the CUDA and NV devices` |
| tinygrad: `null/test_renderer_failures.py::TestCStyleFailures::test_repeat_add`, `test_repeat_mul`, `test_repeat_xor`, `test_repeat_or`, `test_repeat_and`, `test_repeat_sub` | an associative chain is written without its operands' parentheses, a subtraction with them | `CS › render › writes each recorded kernel as its golden states › clang_chain_add.golden`, `clang_chain_mul.golden`, `clang_chain_xor.golden`, `clang_chain_or.golden`, `clang_chain_and.golden`, `clang_chain_sub.golden` |
| tinygrad: `null/test_renderer_failures.py::TestWGSLFailures::test_folded_packed_store` | a packed char access | the WGSL renderer is excluded; its kernel is `CS › render › writes each recorded kernel as its golden states › *_packed_cast.golden` and `CS › clang › on the host › reads four chars as a uint through a cast of their address` |
| tinygrad: `runtime/test_renderer_failures.py::TestCStyleFailures::test_inline_const_alu` | `MAX` of a load and the int above the least | `CS › clang › on the host › takes the maximum of a load and a literal`; `render › writes each recorded kernel as its golden states › *_inline_const_alu.golden` |
| tinygrad: `runtime/test_renderer_failures.py::TestRendererFailures` (2 tests), `device/nv/test_renderer_failures.py` (2 tests) | gated stores on PTX and the Python emulator | dropped: PTX and the Python renderer are excluded; the gated stores of C are `CS › render › writes each recorded kernel as its golden states › *_gated_store_on_threads.golden`, `*_gated_store_in_loop.golden` and `CS › clang › on the host › stores only where its gate holds` |
| tinygrad: `null/test_compile_failures.py::TestCompileFailures::test_interpolate_atari`, `test_add_max_uchar` | kernels that once failed to compile | `CS › render › writes each recorded kernel as its golden states › clang_interpolate_atari_0.golden`, `_1`, `clang_add_max_uchar`; `CS › clang › on the host › every kernel the interpreter runs writes what it computes, whole, cut into pieces and for Windows › clang_interpolate_atari_0`, `_1`; `CS › clang › on the host › every kernel the interpreter cannot run compiles › clang_add_max_uchar` |
| tinygrad: `null/test_compile_failures.py::TestDisassembly::test_float16_alu` | Clang on arm64 adds halves without converting | dropped here: disassembly is `Compiler_cpu`'s; that each `__fp16` operation rounds to a half is `CS › clang › on the host › a kernel over a narrow type wraps and rounds as the interpreter › clang_dtype_f16` |
| tinygrad: `device/cpu/test_cpu.py::TestCPU::test_arch_feats` | the architecture's features reach the compiled code (`vmov` with `avx`) | dropped here: the compiler's flags are `Compiler_cpu`'s; `CS › declarations › each target declares its golden's values › cachekey` pins that Clang's cache table is named after the architecture |
| tinygrad: `device/metal/test_metal.py::TestMetal::test_compile_success`, `test_compile_error` | Metal compiles a kernel, and refuses bad source | `CS › metal › every recorded kernel compiles with the target's toolchain` (86 kernels, skipped without MTLCompiler); the refusal is `Compiler_metal`'s |
| tinygrad: `device/metal/test_metal.py::TestMetal::test_alloc_oom`, `test_failed_newLibraryWithData`, `test_free` | Metal memory and pipelines | dropped: the device's, rig and `tolk.engine` |
| tinygrad: `renderer/cstyle.py` CUDA and HIP sources through NVRTC and comgr (no test) | the sources compile | `CS › cuda › every recorded kernel compiles with the target's toolchain`, `CS › hip › every recorded kernel compiles with the target's toolchain`, skipped where the library is absent; `cuda_dynamic_lane` and `cuda_vector_cast` are expected failures, kernels code generation never hands to CUDA (`cstyle.mli`) |
| tinygrad: `device/cpu/test_call.py::TestExternalCall::test_call_out_param`, `test_call_ret` | a call of an external function by its symbol, `frexp` with an out parameter or `sqrt` for its result | `CS › render › writes each recorded kernel as its golden states › clang_call_out.golden`, `clang_call_ret.golden`; `CG › calls in a kernel › an external function writes through its pointer argument`, `› an external function returns its value` |
| tinygrad: `null/test_call.py::TestCallCodegen::test_call_stack_pointer` | a call whose argument is the address of a register | `CS › render › writes each recorded kernel as its golden states › clang_call_stack.golden` (holds `(unsigned int*)((buf0+0))`) |
| tinygrad: `null/test_call.py::TestCallCodegen::test_compiled_scalar_slots_are_not_call_slots` | the slots of a compiled program's variables | dropped: `ProgramInfo` and `resolve_linear_call`, the engine's (L7) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_binary` | a constant byte table, read through movements | `CS › render › writes each recorded kernel as its golden states › clang_table.golden`; `CS › clang › on the host › reads a constant table`; movements take a table as they take storage, `Op › Named sets › each holds the operations its column of the golden marks › ops.golden` (BINARY among the defines) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_one_lane_stack_runtime_index` | a one-lane stack read at a runtime index is its lane | `CG › stacks › a one-lane stack read at a runtime index is its lane` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_range_bound_after_outer_range` | a range whose end is ordered after another range does not merge with it | `Tolk.Simplify › pm_simplify_ranges › a range whose end is read after another range stays apart from it` |
| tinygrad: `runtime/test_effect.py::TestEffectRetention::test_unused_reduce_dependency` | a value ordered after a reduction it does not read waits on the reduction's source, its ranges ended | `Tolk.Shape › symbolic › ordering › an after waits on a reduction's source, with the reduction's ranges ended` |
| tinygrad: `runtime/test_effect.py::TestEffectRetention::test_group_keeps_custom`, `runtime/test_effect.py::TestEffectFrequency::test_reduce_collapse_keeps_custom`, `test_shrink_range_keeps_custom` | code in the target's language is an effect: it runs at each step of its range, beside a store, in a collapsed sum, or where a store shrinks its range | `CG › effects run as often as written › code in the target's language beside a store runs at each step`, `› … in a collapsed sum runs at each step`, `› … keeps its range's steps`; the code over an axis the kernel upcasts, which tinygrad renders with a vector (D265), or pads, which tinygrad refuses too, `› … in an optimised kernel runs at each step` and `Postrange › axes a call or custom code reads` (the code's rows) |
| tinygrad: `runtime/test_effect.py::TestEffectOrder::test_store_value_behind_coalesced_store` | a store whose value waits on another store is not merged with it | `CG › effects run as often as written › a store whose value waits on a store is not merged with it` (3 rows) |
| tinygrad: `runtime/test_effect.py::TestEffectOrder::test_range_merge_keeps_reduce_order`, `test_range_merge_keeps_loop_order`; `runtime/test_call.py::TestCallInKernel::test_reduce_over_call_keeps_loop_order` | merged ranges keep the order a reduction with effects, or an end, loops in | `CG › effects run as often as written › a reduction whose value stores loops in its ranges' order`, `› a reduction over a call loops in its ranges' order`, `› an end's loops nest by axis, whatever order it lists them in` |
| tinygrad: `runtime/test_effect.py::TestEffectFrequency::test_range_merge_keeps_after_domain`, `test_range_merge_keeps_index_domain`, `test_range_merge_then_shrink`; `runtime/test_custom_kernel.py::TestCustomKernel::test_range_merge_keeps_inner_reduce` | two ranges merge only where every effect runs as often as before | `CG › effects run as often as written › a store ordered after a range runs once per step` (3 rows), `› a store indexed by one of two merged ranges counts its own` (2 rows), `› a merged range shrinks once`, `› a reduction closing one range keeps it apart from the others` |
| tinygrad: `runtime/test_effect.py::TestEffectFrequency::test_padto_gates_store` | a padded range's padding stores nothing: a store ordered after the range, one read before it is stored, and a register counted by a loop | `CG › weak ranges` (the padded counters); `CG › hand-written kernels on the host › a padded range's padding stores nothing` (2 rows) |
| tinygrad: `runtime/test_effect.py::TestEffectFrequency::test_padto_refuses_ungatable` | a pad of an axis custom code or a store of a whole buffer runs along is refused | `Postrange › axes a call or custom code reads › apply_opt refuses a pad of an axis its sources read` (the statement's row); `Postrange › apply_opt › padding › a pad of an axis a whole store runs along is refused` |
| tinygrad: `runtime/test_effect.py::TestEffectOrder::test_snapshot_before_overwrite`, `test_snapshot_before_loop_bound` | a loop that waits on a load, through its ranges or its bound, stores after the load | `CG › hand-written kernels on the host › a loop waiting on a load stores after it`, `› a loop whose bound waits on a load stores after it` |
| tinygrad: `runtime/test_effect.py::TestEffectRetention::test_store_before_empty_loop` | a store ordered before a loop of no trip runs | `CG › hand-written kernels on the host › a store before a loop of no trip runs` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_reduce_as_index`, `test_reduce_over_singleton_range` | a sum read as an index, and a sum over a range of one trip | `CG › hand-written kernels on the host › a sum is the index of a load`, `› a sum over a range of one trip is its source` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_explicit_stage_scalar_index` | a function's stage read at an index, as a value or as a table's index | `custom_kernel_stage` and `custom_kernel_stage_table`, `Tolk.Schedule`'s recorded graphs and schedules; `EN › link and run › stages and sums compute what their programs state` (their rows) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_reduce_axis_and_range`, `test_reduce_singleton_axis_and_range` | a sum of leading axes and of a range of its own, one axis of one element | `reduce_axis_and_range` and `reduce_singleton_axis_and_range`, `Tolk.Schedule`'s recorded graphs and schedules; `EN › link and run › stages and sums compute what their programs state` (their rows) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_explicit_stage_padded_slice`, `test_explicit_stage_free_range_reg`, `test_explicit_stage_no_range_reg` | a stage in global memory stored a slice per step, and register stages over a range the store does not read and over none | `stage_padded_slice`, `stage_free_range_reg`, `stage_no_range_reg`, recorded as above; `EN › link and run › stages and sums compute what their programs state` (their rows) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_explicit_stage_free_range_local`, `test_explicit_stage_no_range_local` | the stages above in workgroup memory | dropped: the CPU, whose programs the schedule goldens record, has no workgroup memory; a local stage's lowering is `CG › recorded kernels` (`stage_in_thread_range`) |
| tinygrad: `runtime/test_effect.py::TestEffectRetention::test_identity_shrink_keeps_offset_effect` | a shrink of every element whose start waits on a store keeps the store before the read | `CG › hand-written kernels on the host › a shrink whose start waits on a store reads after it` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_custom_uop` | code in the target's language has the shape its function states, and its vector value is stored lane by lane | `Tolk.Shape › shapes › code has the shape its function states`; `CG › hand-written kernels on the host › code whose value is a vector stores each of its lanes` |
| tinygrad: `runtime/test_schedule.py::TestSchedule::test_reduce_order_dependency` | a value ordered after a sum it does not read | `after_sum`, recorded as above; `EN › link and run › stages and sums compute what their programs state` (its row) |
| tinygrad: `runtime/test_schedule.py::TestSchedule::test_value_order_dependency_requires_storage` | a constant ordered after a store has no storage to wait on, and is refused | D475: tolk computes the constant and runs the store, `Tolk.Schedule › create_linear_with_vars › values ordered after effects › a constant ordered after a store is the constant, and the store runs` |
| tinygrad: `runtime/test_indexing.py`, `runtime/test_symbolic_ops.py`, `runtime/test_tensor.py` (30f028d1c, 3ffef9fb0, a89a5f9b4) | a `getitem` at a symbolic index of unknown sign, a `UOp` operand of a `Tensor` operation, a big-endian NumPy array | dropped: the frontend is nx |
| tinygrad: `runtime/test_dtype.py::TestFp8sConversions::test_nan_compare` | bounds never prove a float comparison true, a NaN comparing false | `O › vmin and vmax › bound each operation of two intervals as binary_bounds.golden states › binary_bounds.golden` (the float rows of Ops.CMPLT and Ops.CMPEQ) |
| tinygrad: `runtime/test_disk_tensor.py::TestSafetensors::test_column_to_cpu`, `test_bitcast_contiguous_to_cpu` | a view of a disk tensor, bitcast or not, copied to the CPU | dropped: `safe_load` and execution, the frontend's and the engine's; the copy's movements and bitcast move past it, `PR › … › a bitcast copied from a disk is computed after the copy` |
| tinygrad: `runtime/test_multitensor.py` (45e6a265a's tests) | a copy and a store of a multi-device view | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: `runtime/test_effect.py::TestEffectRetention::test_fold_keeps_each_operand_effect_once`, `test_fold_keeps_effect_on_unloaded_value`, `test_simplify_keeps_read_after_store`, `test_valid_gate_after_effect` | a value that folds keeps the stores its operands are ordered after, each once | `CG › hand-written kernels on the host › folds keep each operand's store, once`, `› a fold keeps the store a value is ordered after`, `› a simplified read after a store reads the store`, `› a gate ordered after a store keeps it` |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_add_right_operand_no_overflow` | a signed sum of a sum keeps the right operand's grouping | `CS › render › the host computes a product of a product as it is grouped`: every operation keeps its right operand's grouping (D79), and a signed sum wraps (D342), so a regrouped one computes the same |
| tinygrad: `runtime/test_effect.py::TestEffectOrder::test_dependent_local_ends`, `test_dependent_local_ends_merged_ranges` | an end reading what another end of its threads stored runs after it | `CG › lanes and threads › an end reading the stores of an end of its threads runs after it on CUDA` (2 rows) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_stack_runtime_index_two_axes`, `test_stack_runtime_index_then_getitem`; `runtime/test_effect.py::TestEffectRetention::test_stack_runtime_index_trailing_axis_with_rooted_write`, `test_stack_index_masked_reads_zero`, `test_stack_index_with_rooted_lane_writes`, `test_stack_bounded_index_with_rooted_lane_writes` | a stack read at an index, at two, beside a store, at a masked index, and of lanes ordered after stores | `CG › hand-written kernels on the host › a table read at two ranges reads each element`, `› a table's trailing index is read beside a store`, `› a stack read at a masked index is 0`, `› a table read at a row, then a lane, reads the element`, `› a lane of stored lanes is read after its store`, `› lanes read at a range are read after their stores` |
| tinygrad: `runtime/test_effect.py::TestEffectRetention::test_expand_index_with_ordered_storage`, `test_reshape_index_with_ordered_storage` | an expansion read at an index ordered after a store | `CG › hand-written kernels on the host › an expansion read at an index after a store keeps the store` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_default_range_runs_in_order` | a loop's step reads what the step before stored | `CG › hand-written kernels on the host › each step reads what the step before stored` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_reg_stage_of_padded_value`, `runtime/test_effect.py::TestEffectRetention::test_after_gated_read_nested_gate` | the values of a padded value staged in a register, and of a read gated before and after a store | `CG › hand-written kernels on the host › a padded value staged in registers holds its padding` (2 rows), `› a read gated before and after a store keeps the store` (2 rows) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_index_coordinate_read` | an index a kernel reads without a load | `CG › hand-written kernels on the host › an index no load reads is loaded` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_alloc`, `test_alloc_vec` | an allocation and a buffer of one slot are two registers, of one element or of four | `CG › hand-written kernels on the host › an allocation and a buffer of one slot are two registers` (2 rows) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_int64_loop` | a loop counted in int64 | `CG › hand-written kernels on the host › a loop counted in int64 runs each of its steps` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_read_only_output_after_store` | a kernel that writes one output and reads another | `custom_kernel_both_outputs`, `Tolk.Schedule`'s recorded graph, schedule, linear and values |
| tinygrad: `null/test_uop_graph.py::TestUOpGraph::test_index_lanes_permute` | the lanes of a view | `CG › index_lanes` (every test) |
| tinygrad: `null/test_uop_graph.py::TestUOpGraph::test_cast_alu_fold`, `test_bool_load_through_pointer_bitcast`, `test_bool_param_with_another_consumer`, `test_bool_view_with_another_consumer`, `test_bool_reg_buffer`; `runtime/test_dtype.py::TestBitCast::test_bool_storage_any_byte`, `test_bitcast_int8_to_bool` | storage of booleans holds bytes: any but 0 reads as true, and true is stored as 1 | `CG › booleans in storage, on the host` (every test); `Tolk.Spec › Specifications › each judges each recorded node as its golden states › verdicts.golden` (`a parameter of booleans`, `a register buffer of booleans`, `a load of a boolean`) |
| tinygrad: `runtime/test_dtype.py::TestFloatDType::test_float_to_uint_upper_half` | a float past the signed type's greatest value converts to the unsigned type | `CS › clang › on the host › a float in an unsigned type's upper half converts to its integer`, and on each GPU |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_int64_min_const` | a constant of int64's least value | `CS › clang › on the host › stores each integer constant as its type holds it`; its comparison: `› a signed integer's sum, difference, product, negation and left shift wrap at its width, as Ops.exec_alu computes them` |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_shl_bitcast_half` | a left shift of a half's bits wraps at 16 bits | `CS › clang › on the host › a signed integer's sum, difference, product, negation and left shift wrap at its width, as Ops.exec_alu computes them` |
| tinygrad: `null/test_linearizer.py::TestLinearizer::test_pad_of_relu_gates_load` | a padded positive part gates its load alone | `CG › gated loads › a pad of a positive part gates its load alone` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_index_vector_bitcast_widen`, `test_index_vector_bitcast_narrow` | a bitcast of a value with a shape to a type of another size | `CG › hand-written kernels on the host › a bitcast of a loaded value to a wider type reads its lanes' bits`, `› a bitcast of a value to a narrower type reads its lanes' bits` |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernel::test_index_shaped_value_after_range`, `runtime/test_effect.py::TestEffectFrequency::test_reduce_keeps_shaped_value_effect_count` | a value with a shape ordered after a range or a store | `CG › hand-written kernels on the host › a value with a shape ordered after a range is read at its lane`, `› a sum of a value with a shape after a store stores once a trip`; an upcast index offset ordered after a store, `› upcast lanes whose offset waits on a store read each lane after it` |
| tinygrad: `null/test_custom_kernel.py::TestCustomKernel::test_index_wmma_after_range` | a tensor core product ordered after a range is one product | dropped: `AMDLLVMRenderer` is excluded (README); the index of a value after its effects is the rows above |
| tinygrad: `runtime/test_after.py::TestAfterCounterexamples::test_older_dependency_preserves_selected_state`, `test_shared_readers_after_older_dependency` | a state after a kernel the state under it already follows reads every write under it | `after_older_write`, `readers_after_older_write`, `after_older_and_new_write`, `Tolk.Schedule`'s recorded graphs, schedules and values; `after_part_of_older_write`'s kernel graph alone (D182) |
| tinygrad: `runtime/test_after.py::TestAfterCounterexamples::test_sibling_afters_rejected`, `test_write_into_newer_state_allowed` | two AFTERs over one state raise, unless one stores into the state the other makes | `Tolk.Schedule › create_linear_with_vars › two writes over one state`; `write_over_written`'s recorded linear and its values (D474) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernelSharded::test_reduce_device_range`, `test_reduce_device_range_not_copy` | a reduce over a device range is refused, and a kernel between devices that is no copy | dropped: `AxisType.DEVICE` is excluded (README) |
| tinygrad: `null/test_uop_symbolic.py::TestSymbolic::test_bool_and_not_or_absorption` | `(!x \| y) & x` is `y & x` | `S › sym › makes each recorded simplification, within its recorded bounds › tests.golden › class=TestSymbolic test=test_bool_and_not_or_absorption` |
| tinygrad: `runtime/test_symbolic_ops.py::TestSymbolicOps::test_slice_pad_sum` | a range's bound stays whole when an index simplifies under its gate | dropped: the frontend is nx; `CG › reduces under a uniform gate › a sum gated by a clause its loads are gated by too` reads a load gated by its loop's own clause |
| tinygrad: `runtime/test_multitensor.py` (2f2ff0349's, 5ae08e3b8's and 21306f38f's tests), `runtime/test_custom_kernel.py` (292208a22's tests) | sharded stacks and indices | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: `null/test_device.py`, `runtime/test_linearizer.py` (8dd18bd5f), `test/helpers.py`, `null/test_hcq2.py`, `testextra/test_hevc.py` (d00f5bfb5) | a constant's device, and the queue batches' record | dropped: the frontend is nx, and `hcq2.py` is excluded (README) |
| tinygrad: `uop/symbolic.py` "ALU/variable min==max -> CONST" and the other folds of an index (no test targets them) | an effect at an index or of a value that folds to a constant, or whose range shrinks to a guard that then folds, runs once per step of the ranges they read, and not in a loop of no trip (D280) | `CG › effects at an index that folds run as often as written › a store at a quotient that is 0 counts its loop's steps` (4 rows), `› a store in a loop of at most one step stores only when it steps` (4 rows), `› a store of a value that folds stores only when its loop steps` (2 rows), `› a store at a guarded quotient that is 0 counts the guarded steps`, `› code in the target's language at an index that folds runs at each step` (2 rows), `› a store at an index that folds runs once per step of its loops` |
| tinygrad: `codegen/opt/postrange.py` `apply_opts`, `shift_to` and `PADTO` (no test targets them) | a store that names fewer cells than it has points along its weak ranges is refused before any optimisation; a range of trips not known at launch takes no lanes or threads; a pad guards every access along it (D333) | `CG › weak ranges` (26 tests, those on CUDA skipped without it) |
| tinygrad: `codegen/opt/postrange.py` `shift_to`, `upcastable_dims` and `convert_weak_to_global` (no test targets them) | a range takes no lanes where a register store or a loop's condition depends on it, and a weak range no threads where its steps share storage with the code around it (D340) | `CG › lanes and threads` (11 tests, those on CUDA skipped without it) |
| tinygrad: `uop/ops.py` `UOp.store` and `tensor.py` `Tensor.assign` into a broadcast (no test targets them) | a store through an expand that stretches an axis, or a view of one, is refused when its graph is prepared, an inline call's included (D345) | `Tolk.Prepare › prepare_rangeify › broadcast stores` (a table of 11 views, a symbolic size among them, and 4 tests) |
| tinygrad: `uop/ops.py` `UOp.custom_kernel` with a written view (no test targets them) | a call compiled on its own writes through storage, a run of it from the first element or a row a loop moves along, is refused any other written argument, a constant, and a value a loop moves along that is no row, and reads any other view at its elements (D350) | `Tolk.Prepare › prepare_rangeify › calls compiled on their own` (3 tables); `Tolk.Launch › create_linear_with_vars › calls of views` (the calls that read and write views); `Tolk.Schedule › create_linear_with_vars › calls of views` (the refusals) |
| tinygrad: `runtime/test_effect.py::TestEffectFrequency::test_shrink_range_keeps_ungated_index`, `test_shrink_range_keeps_ungated_store`, `test_shrink_range_keeps_store_gated_otherwise`, `test_shrink_range_keeps_symbolic_end` | a range shrinks to its guards only where every access and effect is guarded, and never past its end | `CG › effects run as often as written › an index unguarded in one store keeps its range's steps`, `› an unguarded store keeps its range's steps`, `› a store guarded otherwise keeps its range's steps`, `› a guard past a variable end shrinks to the end` |
| tinygrad: `device/cpu/test_call.py::TestExternalCall::test_call_keeps_range`, `test_call_keeps_reduce` | a call is an effect: it keeps its range's steps, and runs at each step of a collapsed sum | `CG › effects run as often as written › a call keeps its range's steps`, `› a call in a collapsed sum runs at each step` |
| tinygrad: `null/test_uops.py::TestMemoryCoalescing::test_store_deps_ignore_reg_stores`, `test_store_deps_ignore_local_stores`, `test_store_deps_local_waits_on_global_stores` | stores merge at one depth of the stores they wait on, global ones counting global stores alone | `Tolk.Coalesce › memory_coalescing › stores waiting on stores` (3 tests) |
| tinygrad: `runtime/test_custom_kernel.py::TestCustomKernelArgs::test_variable_arg_is_not_copy` | a kernel of a buffer and a variable is no copy | `Tolk.Schedule › create_schedule › orders each recorded kernel graph as its golden states › custom_kernel_variable_arg_schedule.golden`, its linear, where the copy rule merged the kernel's ranges; the value the kernel computes under `SPLIT` is the engine's run of the schedule, dropped with `Tensor.custom_kernel` |
| tinygrad: `runtime/test_assign.py::TestAssign::test_assign_reads_behind_other_after` | an assign whose value reads another buffer's state does not store its value apart | `Tolk.Schedule › create_schedule › orders each recorded kernel graph as its golden states › assign_reads_behind_other_after_schedule.golden`, its linear (two kernels) |
| tinygrad: `runtime/test_arange.py::TestIndexing::test_index_compared_with_offset` | an equality of two values read at a gathered index is not lifted back and forth | `Tolk.Simplify › pm_load_collapse › an equality of two values read at the selected index is reached` |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_shr_long_of_small_value`, `test_mod_long_of_int_min` | an int64 shift by 32 and the least int32's remainder by -1 stay int64 | `Tolk.Symbolic › sym › values › keeps an int64 operation whose int32 form has no value at int64` |
| tinygrad: `runtime/test_dtype_alu.py::TestDTypeALU::test_float_reassociate_consts` | `(1 + 1e8) - 1e8` is `0` | `Tolk.Symbolic › sym › values › keeps a float graph's value bit for bit` (row `constants, like terms and selections of a sum regrouped`) (D24) |
| tinygrad: `runtime/test_dtype.py::TestUint8DType::test_uint8_to_int8_overflow_compare` | an integer cast to a signed type it leaves can be negative | `Tolk.Ops › vmin and vmax › of an integer cast to a signed type it leaves wrap` (D24) |
| tinygrad: `device/cpu/test_custom_kernel.py::TestCustomKernel::test_simple_from_source`, `test_simple_from_source_alt` | a program from hand-written C | dropped: `Tensor.custom_kernel` of a `SOURCE`, the frontend's and the engine's |
| tinygrad: `runtime/test_uops.py::TestNonFloatUOps` `test_shr_int32`, `test_shl_int32` (C-style skips), `TestBitcastBufferView`, `null/test_uops.py::TestBitcastBufferView::test_render` | shifts and a bitcast view of a buffer, compiled | `CS › code_for_op › render writes each native operation as code_for_op does` (shifts on every renderer); `CS › render › writes each recorded kernel as its golden states › *_shrunk_bitcast.golden` (the bitcast of a shrunk view `test_render` builds), `*_packed_bitcast.golden`; `CS › clang › on the host › reads two uints as a ulong through a bitcast of a shrunk buffer` (`test_load`'s values), `› reads four chars as a uint through a bitcast of their buffer`; the other value tests run on a device, the engine's (L7) |
| tinygrad: `null/test_uops.py::TestFastIdiv::test_max_keeps_bound_for_idiv` (`CStyleLanguage(Target())`) | the base language has no `MAX` | `CS › declarations › each target declares its golden's values › code_for_op › declarations.golden` (no row lists `MAX`) |
| tinygrad: `null/test_linearizer.py::TestLinearizerRenderers::test_upcast_with_locals_cpu` | Clang renders a kernel with a local split | dropped: an expected failure in tinygrad |
| tinygrad: `runtime/test_arange.py` embedding backward tests, `runtime/test_linearizer.py::TestLinearizer::test_where_fold`, `null/test_tensor.py` index dtype tests, `null/test_device.py::TestDevice::test_compiler_autodetect_fallback` | renderer checks in skip conditions and whole programs | dropped: skip conditions and realizations, the engine's (L7) |
| tinygrad: `renderer/cstyle.py` `ClangRenderer` (no test) | kernels run as their graph says | `CS › clang › on the host` (13 tests on known values, each also `CS › clang_in_pieces › writes what the whole kernel writes`); law `CS › clang › on the host › every kernel the interpreter runs writes what it computes, whole, cut into pieces and for Windows` (65 kernels, 10 random inputs each, interpreted once and run whole, cut into pieces and, on an x86_64 host, compiled for Windows; the others excluded in the suite with their reasons) |
| D17: `renderer/cstyle.py` `CStyleLanguage._render` C promotion of narrow operands | each inlined scalar operation on a signed char, short or `__fp16` that its user does not store is cast back to its type, and unsigned ones take tinygrad's `pm_narrow_uint`, as D17 states | `CS › render › writes each recorded kernel as its golden states` (the 13 cases whose kernels D17 narrows: each golden is tinygrad's source for the kernel with those casts); `CS › clang › on the host › wraps each operation on unsigned chars`; law `CS › clang › on the host › a kernel over a narrow type wraps and rounds as the interpreter` (12 kernels, inputs over each type's whole range) |
| tinygrad: `codegen/__init__.py` `guard_zero_divisor`, `runtime/test_ops.py::TestOps::test_div_mod_zero` | an integer's quotient by 0 is 0, its remainder the dividend | `CS › clang › on the host › a division by 0, the least value's by -1 and a shift past the width are what Ops.exec_alu computes`, each GPU's the same; `CG › hand-written kernels on the host › an emulated 64-bit division by 0 is 0, its remainder the dividend` |
| D342: `renderer/cstyle.py` `CStyleLanguage.code_for_op` signed, division and shift operators, `uop/symbolic.py` `symbolic_simple` `x//x` | signed overflow, a division of the least value by -1 and a shift at or past the width compute the values D342 states, where C leaves them undefined; a committed `x // x` is 0 at 0, and a weak one 1 (`Op.Div`) | `CS › clang › on the host › a signed integer's sum, difference, product, negation and left shift wrap at its width, as Ops.exec_alu computes them`, `CS › metal › on Metal ›`, `CS › cuda › on CUDA ›`, `› on NV ›` and `CS › hip › on AMD ›` the same; the goldens of every kernel with such an operation; `CS › clang › on the host › a division by 0, the least value's by -1 and a shift past the width are what Ops.exec_alu computes` and `› an 8- or 16-bit integer shifted by a uint32 count is what Ops.exec_alu computes`, each GPU's the same; `Tolk.Codegen › constants past the width › on the host › a shift by a literal or weak count of any size computes the shift`, `› on each GPU ›` the same; `Tolk.Decomp_dtype › pm_dtype_decomps › 64-bit integers › an emulated 64-bit shift reads the whole of its count`, on the host; `Tolk.Shape › symbolic_simple › counts and exponents › a shift of constants folds by its count, of any size`; the goldens of every kernel with such an operation; `Tolk.Shape › symbolic_simple › identities › x // x is 1 where x's bounds hold no 0`, `› a weak x // x is 1, its divisor assumed not 0, whatever its bounds` and `› a committed x // x stays where x's bounds hold 0`; the goldens of every kernel with such a division |
| D403: `uop/symbolic.py` `symbolic_simple`, `uop/weak.py` `commit_srcs_at` a power's exponent | a weak exponent keeps its value past its base's type, where tinygrad wraps it: `0 ** 65536` at uint16 is 0, where it is 1 | `Tolk.Codegen › a power by an exponent of any size computes the power`; `Tolk.Symbolic › sym › powers › folds a power of committed constants as repeated products do` |
| D413: `mixin/elementwise.py` `_broadcasted`, `uop/weak.py` `commit_srcs_at` a literal under a committed operation | the literal holds the value its operation's type gives it from construction, where tinygrad reads it as written | `Ops › integer literals`; `Codegen › constants past the width` (every operation and type, the product and conjunction by 0 at the width, D342's weak count) |
| tinygrad: `runtime/test_dtype.py::TestBFloat16DType::test_bf16_floor` | a bfloat16 floor, which lowers to a trunc, on a device | `CS › metal › truncates a bfloat16 in float32`, `› compiles a kernel that truncates a bfloat16` (skipped without MTLCompiler); `CS › cuda › leaves a bfloat16 truncation to htrunc`; `CS › render › writes each recorded kernel as its golden states › metal_transcendental_bf16.golden` |
| tinygrad: `renderer/cstyle.py` `base_rewrite` a float8 conversion on CUDA saturates | a value or constant converts as the folder does: e4m3 with the saturating constructor, e5m2 without saturation, an overflow to its infinity (D508) | `CS › render › writes each recorded kernel as its golden states › cuda_dtype_fp8*`, `cuda_inf_nan_fp8*`, `cuda_constants`; NVRTC: `CS › cuda › every recorded kernel compiles with the target's toolchain`; `Tolk.Codegen › casts to an 8-bit float › on the host › give the value Dtype.truncate gives, at the formats' bounds`, `› on each GPU ›` the same, run on fudge's CUDA and NV |

## Isa

The suite is `Tolk.Isa` (`renderer/isa/`), on the toy instruction set of
`support/toy.ml`.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `renderer/x86.py` `vdef`, `rdef`, `regs`, `register_choices`, `LinearContext` (no test) | the registers a line defines, and those that hold a value | `Tolk.Isa › registers`, `Tolk.Isa › instructions` (every test) |
| tinygrad: `renderer/x86.py` `alloc_vregs` (no test) | the registers a selected instruction is given, and the compare before its reader | `Tolk.Isa › with_registers` (every test) |
| tinygrad: `renderer/x86.py` `pre_isel_matcher`, `gated_load`, `gated_store` (no test) | gated accesses and register buffers before selection | changed (D541): `Tolk.Isa › readies a kernel` (every test) |
| tinygrad: `null/test_isel.py::TestIselX86::test_register_store_is_effect` | a sum, which stores into a register, compiles | `Tolk.Isa › readies a kernel`, its sums of products |
| tinygrad: `null/test_isel.py::TestIselX86`, its other 5 tests | the x86 instructions selected | §X86 |

## X86

The suites are `X86` (`renderer/x86/test_x86.ml`) and `x86 selection`
(`renderer/x86/test_selection.ml`), written `selection` below. `encodings` below
is the first's `assemble › gives the bytes of encodings.txt`, whose lines hold
each case's instruction or one of its shape.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_encodings.py::TestEncodingsX86::test_base_address, test_rsp_base_address, test_rbp_base_address, test_base_index_address, test_r12_index_address, test_complex_address_8bit_disp, test_complex_address_32bit_disp | the bytes of an address: the SIB byte of rsp and r12, the displacement of rbp and r13, an index, a displacement in one byte and in four | encodings |
| tinygrad: null/test_encodings.py::TestEncodingsX86::test_8bit_legacy_encoding, test_lower_8bits_reg, test_64bit_legacy_encoding, test_width_from_dtype | the opcode and prefixes of each width, and REX for the low byte of rsp, rbp, rsi and rdi | encodings |
| tinygrad: null/test_encodings.py::TestEncodingsX86::test_compact_vex_encoding, test_long_vex_encoding, test_reg_in_imm_field | a VEX prefix of two bytes and of three, and a register in a last byte | encodings |
| tinygrad: null/test_encodings.py::TestEncodingsX86::test_rsp_index_address | an index rsp stands for none | dropped: an address states that it has no index, and X86 › assemble refuses › an index rsp |
| tinygrad: null/test_encodings.py::TestEncodingsX86::test_16bit_legacy_encoding | `movsx ax, dl` | dropped: no row extends to 16 bits, since the upper bits of a register that holds 16 are unspecified; the prefix of 16 bits is in encodings |
| tinygrad: null/test_encodings.py::TestEncodingsX86::test_write_mem, test_two_address_load, test_disp_imm_same_value | `vpextrd` to memory, `cmovne` and `imul` from it, and an immediate stored | encodings holds the immediate stored; dropped: the others, since no row folds a load or a store into another instruction |
| tinygrad: null/test_encodings.py::TestEncodingsX86::test_cmove_ignore_cmp | the compare a `cmov` reads is no operand of its bytes | selection › a listing › of scalars |
| tinygrad: null/test_encodings.py::TestEncodingsX86::test_large_offset | an offset beyond a displacement is in a register | selection › a listing › of a loop and an address past 32 bits |
| tinygrad: null/test_isel.py::TestIselX86::test_cmove | selections of integers by compares | changed: selection › an operation is what the interpreter computes › WHERE by CMPLT and WHERE by CMPNE, and a listing › of scalars; each selection has a compare of its own |
| tinygrad: null/test_isel.py::TestIselX86::test_vinsertps | lanes of two vectors in one | changed: selection › a vector holds the lanes it is made of; no `vinsertps` is selected |
| tinygrad: null/test_isel.py::TestIselX86::test_complex_address | a base, a scaled index and a displacement | selection › a listing › of a product by tiles of 6 x 16 |
| tinygrad: null/test_isel.py::TestIselX86::test_register_casts | a value read at another type keeps its width | selection › an operation is what the interpreter computes › CAST and BITCAST, of every pair of types |
| tinygrad: null/test_isel.py::TestIselX86::test_int64_range_bound_not_imm32 | a loop's bound past 32 bits is in a register | selection › a listing › of a loop and an address past 32 bits |

## C

The suite is `Tolk.C` (`runtime/support/c/`), written `C` below.
`findlib_trees.golden` holds 41 searches of `DLL.findlib`, each a tree of
files, an environment and the paths searched, with the file tinygrad finds:
25 run as Linux searches and 16 as macOS's, whatever the platform that
generated them, and each row runs on its own platform. No tinygrad test covers
`findlib`.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `runtime/support/c.py` `DLL.findlib` (no test) | `NAME_PATH` naming a file wins, an empty or missing one is passed over, a directory it names is searched first | `C › findlib › finds in each tree the file the golden names › findlib_trees.golden › platform=* case=name_path_*` |
| tinygrad: `runtime/support/c.py` `DLL.findlib` (no test) | `LD_LIBRARY_PATH` then the system's directories then `extra_paths`, in order, empty entries ignored, missing directories skipped | `C › findlib › finds in each tree the file the golden names › findlib_trees.golden › platform=* case=ld_library_path_*`, `extra_paths_order`, `missing_dirs_skipped`; `C › findlib › searching two lists of directories finds the first of each search` (the law) |
| tinygrad: `runtime/support/c.py` `DLL.findlib` (no test) | Linux: `lib<p>.so[.0-9]*` that starts as an ELF file; linker scripts, directories, dangling links and other names passed over | `C › findlib › finds in each tree the file the golden names › findlib_trees.golden › platform=linux case=version_*`, `linker_script_*`, `other_names_rejected`, `directory_named_as_library`, `symbolic_link_to_elf`, `dangling_symbolic_link` |
| tinygrad: `runtime/support/c.py` `DLL.findlib` (no test) | Linux: several ELF candidates in one directory | `C › findlib › the first ELF file in the order of names is found`. tinygrad takes the first that `iterdir` lists, in an order the file system chooses |
| tinygrad: `runtime/support/c.py` `DLL.findlib` (no test) | macOS: `lib<p>.dylib`, `<p>.dylib`, `<p>`, in that order per directory; a dangling link inside a framework | `C › findlib › finds in each tree the file the golden names › findlib_trees.golden › platform=darwin case=*`; `C › findlib › MTLCompiler is found among macOS's private frameworks` |
| tinygrad: `runtime/support/c.py` `DLL.findlib` (no test) | an absolute path is taken if it is a file, else the next path is searched; each path is searched through every directory before the next | `C › findlib › finds in each tree the file the golden names › findlib_trees.golden › platform=* case=absolute_*`, `paths_before_directories`, `name_path_dir_each_path` |
| tinygrad: `runtime/support/c.py` `DLL.findlib` (no test) | not found | `C › findlib › a name nowhere is not found`, `no paths find nothing, even with a directory that holds the name`; `C › findlib › finds in each tree the file the golden names › findlib_trees.golden › platform=* case=not_found`, `no_paths` |
| tinygrad: `runtime/support/c.py` `DLL.findlib` (no test) | the system's directories on Linux, `/lib/<MULTIARCH>` among them | `C › findlib › the C library is found among Linux's library directories`; `C › multiarch › is Debian's tuple of the host's machine` |
| tinygrad: `runtime/support/c.py` `DLL.findlib` `libc` and `m` on macOS | `/usr/lib/lib<nm>.dylib` returned without a search | dropped: no caller of `C.findlib` loads the C or math library |

## Compiler_cpu

The suite is `Tolk.Compiler_cpu` (`runtime/support/compiler_cpu/`),
written `CPU` below. `kernels.golden` holds the kernels it renders with
`Cstyle.clang`: `add` and `half_add`, the `Tensor` programs of tinygrad's tests,
and `sqrt`. CC is read once per process, so the tests tagged `no-clang` run in
a second process, where CC names a program that does not exist, and the test
tagged `slp-clang` in a third, where CC runs Clang with its straight-line
vectorizer on. A test that
compiles for a machine the installed Clang has no backend for, or disassembles
an object the installed objdump cannot read, skips.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `device/cpu/test_cpu.py::TestCPU::test_arch_feats` | `x86_64,x86-64,avx` puts `vmov` in the add kernel, `-avx` does not | `CPU › arch › the add kernel moves vectors with vmov iff AVX is on: › x86_64,x86-64,avx`, `› x86_64,x86-64,-avx` |
| tinygrad: `null/test_compile_failures.py::TestDisassembly::test_float16_alu` | on an arm64 processor with fp16 a half addition has no `fcvt` | `CPU › arch › a half addition on arm64 converts iff fp16 is off` (`arm64,generic,fp16`) |
| tinygrad: `null/test_elf.py::TestElfLoader::test_clang_jit_compiler_external_raise`, `test_load_clang_jit_strtab`, `test_link` | the loader refuses an unresolved symbol, reads `.rela.text`, links libm | dropped: loading is rig's (`Rig.Image`); that the compiled object needs nothing of a library is `CPU › objects › a square root's object runs without a library` |
| tinygrad: `runtime/support/compiler_cpu.py` `-fno-math-errno` (no test) | a square root is an instruction, not a call | `CPU › objects › a square root is one instruction on › x86_64,x86-64`, `› arm64,generic`; `CPU › objects › a square root's object runs without a library` |
| tinygrad: `runtime/support/compiler_cpu.py` `-ffixed-x18` (no test) | x18 is left alone on arm64 | `CPU › arm64 › x18 is left alone` |
| tinygrad: `runtime/support/compiler_cpu.py` features (no test) | arm64 `f` is `+f` and `-f` is `+nof`; riscv64 joins features as extensions, `native` is `rv64g` | `CPU › arch › a half addition on arm64 converts iff fp16 is off:` (2), `a loop on arm64 uses vector registers iff simd is on:` (2), `a feature on riscv64 is an extension the processor gains:` (2), `a feature disabled on riscv64 is refused`, `native on riscv64 is rv64g` |
| tinygrad: `runtime/support/compiler_cpu.py` the arch assertion and `unsupported arch` | a malformed arch or another machine is refused | `CPU › arch › an arch of fewer than two fields is refused, named:` (3), `another machine is refused, named:` (3) |
| tinygrad: `runtime/support/compiler_cpu.py` `Compiler.__init__` cache key | `compile_clang_obj_` and the arch's fields joined by `_` | `CPU › cache › objects are cached in the table of the Clang run, the architecture and a digest` (3), `the table is named with ccache off`, `a cached object is served without a Clang that runs` |
| tinygrad: `runtime/support/compiler_cpu.py` `disassemble` | `objdump -d` of the object | `CPU › disassemble › prints what objdump prints of the object` |
| none | determinism | `CPU › objects › a source compiles to the same object each time` |

## Compiler_cuda

The suite is `Tolk.Compiler_cuda` (`runtime/support/compiler_cuda/`),
written `CUDA` below. Settings are read when the program starts, so the tests
tagged `no-library` run in a second process, where `NVRTC_PATH` names a file
that is no library, which the compiler finds and whose workers answer each
compile with the reason: they hold the claims every compiler's workers share,
on every system. Those tagged `no-spawn` and `unrunnable-memory` run in a
third and a fourth. The fork tests, `Tolk.Compiler_cuda (fork)`, written
`CF` below, run in a program that spawns no domain, with NVRTC and with the
file that is no library. The tests of NVRTC itself skip without it; they pass
against NVRTC 12.8 on Linux arm64 and 13.4 on Linux x86_64.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `runtime/support/compiler_cuda.py` `NVRTCCompiler.compile` (no test) | PTX and cubins | `CUDA › nvrtc › compiles a kernel to PTX for its architecture`, `compiles a kernel to a cubin with ~ptx:false`; `CUDA › compiles in processes of their own › kernels compiled on several domains at once are the bytes they are compiled to in turn` |
| tinygrad: `runtime/support/compiler_cuda.py` `nvrtc_check` | `Nvrtc Error`, NVRTC's error string and log | `CUDA › nvrtc › a rejected source raises Compile_error with NVRTC's error and log` |
| tinygrad: `runtime/support/compiler_cuda.py` `NVRTCCompiler.__init__` cache key | `compile_<cache_key>_<arch>` | `CUDA › nvrtc › the table` (6 tests) |
| tinygrad: `runtime/support/compiler_cuda.py` `NVRTCCompiler.__init__` include paths | `-I` of `CUDA_PATH`'s `include` | `CUDA › nvrtc › searches headers in include of the directory Setting.cuda_path names` |
| tinygrad: `runtime/support/compiler_cuda.py` `cuda_disassemble` | `ptxas` then `nvdisasm`, diagnostics and file cleanup | `CUDA › nvrtc › disassembling invalid PTX prints why and leaves no file`, `disassembling an invalid cubin prints why and leaves no file` |
| tinygrad: `runtime/support/compiler_cuda.py` `NVRTCCompiler.__init__` (`nvrtcVersion`) | making the compiler without NVRTC fails | `CUDA › nvrtc › without NVRTC, making a compiler raises Failure naming NVRTC_PATH` |
| D5 | compiles in processes of their own, which load the library and serve in turn: a library found that does not load is a `Compile_error` at each compile, a killed or crashing process is a `Compile_error` naming the signal, or saying it ended where `SIGCHLD` is ignored, and fails that compile only, a killed idle process is replaced, with `SIGCHLD` ignored too, a worker starts with every signal at its default and none blocked, ended workers' temporary directories go, NVRTC's cache of binaries stays empty, a process that cannot start is `Failure`, a memory file that cannot run gives way to the cache, a forked process starts its own, a process with closed standard streams compiles alike, and a worker in a compile ends with its parent and removes its directory | `CUDA › compiles in processes of their own` (every test); `CUDA › nvrtc › a library that does not load raises Compile_error naming the file`, `a compile in turn is served by the idle worker, with its answer`, `a process that cannot start raises Failure naming the worker`; `CF › a forked process` (2 tests); `CF › a worker › in a compile whose parent is killed ends and removes its directory, though a process forked from the parent lives` |
| tinygrad: `device/nv/test_renderer_failures.py`, `runtime/test_renderer_failures.py` | kernels that once failed to render | dropped here: rendering is `Cstyle`'s section; `Tolk.Cstyle › cuda › every recorded kernel compiles with the target's toolchain` compiles every CUDA kernel |

## Compiler_amd

The suite is `Tolk.Compiler_amd` (`runtime/support/compiler_amd/`),
written `AMD` below. The tests tagged `no-library` run in a second process,
where `COMGR_PATH` names a file that is no library, which the compiler finds,
and the one tagged `no-spawn` in a third. The claims every compiler's workers
share are `CUDA`'s. The tests of comgr itself skip without it; no machine of
the default run has ROCm.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `runtime/support/compiler_amd.py` `compile_hip` (no test) | HIP to a code object; `.text` sources assembled | `AMD › hip › compiles a kernel to a code object`, `assembles a source whose first line is .text`; `AMD › compiles in processes of their own › kernels compiled on several domains at once are the bytes they are compiled to in turn` |
| tinygrad: `runtime/support/compiler_amd.py` `HIPCompiler.compile` | comgr's failure is a `CompileError` | `AMD › hip › a rejected source raises Compile_error with comgr's step and log`, `a source comgr rejects raises Compile_error` (5 rows) |
| tinygrad: `runtime/support/compiler_amd.py` `HIPCompiler.__init__` cache key | `compile_hip_<arch>` | `AMD › hip › the table` (3 tests) |
| tinygrad: `runtime/support/compiler_amd.py` `disassemble` | `llvm-objdump` of the code object | `AMD › hip › disassembles a code object as llvm-objdump does` |
| tinygrad: `runtime/support/compiler_amd.py` `HIPCompiler.__init__` | making the compiler without comgr fails; comgr under `ROCM_PATH` | `AMD › hip › without comgr, making a compiler raises Failure naming COMGR_PATH`, `finds libamd_comgr.so in lib of the directory Setting.rocm_path names` |
| D5 | compiles in processes of their own, which load the library and serve in turn: a library found that does not load is a `Compile_error`, a crash is a `Compile_error` naming LLVM's error and fails that compile only, a rejected source or another architecture leaves the next compile its own, comgr's own cache stays empty, a crash leaves no temporary file, a worker in a compile ends with its parent and removes its directory with comgr's files | `AMD › hip › a library that does not load raises Compile_error naming the file`, `a source that ends its process raises Compile_error with how it ended and LLVM's error`, `a process that cannot start raises Failure naming the worker`; `AMD › compiles in processes of their own` (every test) |
| tinygrad: `amd/hw/*` (`HIPCompiler` through `amd/hw/helpers.py`) | instructions on AMD hardware | dropped: they run on the device, the executor's |
| tinygrad: `device/amd/test_llvm.py` | `AMDLLVMCompiler` | dropped: the LLVM compilers are excluded (README) |

## Compiler_metal

The suite is `Tolk.Compiler_metal` (`runtime/support/compiler_metal/`),
written `M` below. It covers `MetalCompiler`, the part of `ops_metal.py` that
precedes `Cstyle` (DIVERGENCES D4). Settings are read when a process starts,
so the tests tagged `no-library` and `no-spawn` run in processes where
`MTLCOMPILER_PATH` names a file that is no library, `no-symbol` and
`no-service` where it names a stand-in library of the suite's, and
`unwritable-cache`, `unrunnable-cache` and `program-changed` where
`XDG_CACHE_HOME` names a file or a directory of the sandbox. The claims every
compiler's workers share are `CUDA`'s, forks among them. The tests of
MTLCompiler itself skip elsewhere than on macOS.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `device/metal/test_metal.py::TestMetal::test_compile_success` | a kernel compiles to a library | `M › compiler › compiles a kernel to a Metal library` |
| tinygrad: `device/metal/test_metal.py::TestMetal::test_compile_error` | `CompileError` on bad source | `M › compiler › a rejected source raises Compile_error with the compiler's message` |
| tinygrad: `device/metal/test_metal.py::TestMetal::test_alloc_oom`, `test_failed_newLibraryWithData`, `test_free` | the device's memory and pipelines | dropped: the device is rig's and `tolk.engine`'s |
| tinygrad: `runtime/ops_metal.py` `MetalCompiler.compile` (no test) | the reply's data starts after the header and the warnings | `M › compiler › a source that draws warnings compiles to a Metal library` |
| tinygrad: `runtime/ops_metal.py` `MetalCompiler.compile` (no test) | the Metal version by macOS, `-fno-fast-math` | `M › compiler › the language is the latest the running macOS compiles kernels of`, `fast math is off` |
| tinygrad: `runtime/ops_metal.py` `MetalCompiler.__reduce__` | one compiler per forked process | dropped: no pickling; `Tolk.Compiler_cuda (fork) › a forked process` (2 tests) pins that a forked process compiles with processes of its own, for every compiler's workers |
| tinygrad: `runtime/ops_metal.py` `MetalCompiler.disassemble` | the applegpu disassembler | `M › compiler › disassembly prints nothing` (README) |
| tinygrad: `runtime/ops_metal.py` cache key | `compile_metal_direct` | `M › compiler › the table` (4 tests; the first 3 on every system) |
| tinygrad: `runtime/ops_metal.py` `MetalCompiler` (the framework loaded with the class, its service made by `__init__`) | making the compiler finds MTLCompiler, or fails | `M › compiler › without MTLCompiler, making a compiler raises Failure naming MTLCOMPILER_PATH`, `making a compiler starts no process` |
| D5 | compiles in processes of their own, which load MTLCompiler, make its service and serve in turn: a library found that does not load, lacks MTLCompiler's functions or makes no service is a `Compile_error` from a process that lives, compiles at once are the bytes of compiles in turn, a worker started with `SIGCHLD` ignored compiles, a process that cannot start is a `Failure`, a cache that cannot hold or run the program gives way to the temporary directory, a program file that is a link, writable by others, quarantined, changed or removed is written again before it runs, one another process writes again while it is checked runs, and a compile the table holds starts no process | `M › compiler › a library that does not load raises Compile_error naming it`, `a library without MTLCompiler's functions …`, `a library that makes no service …`, `a process that cannot start raises Failure naming the worker`; `M › compiles in processes of their own` (every test); `M › a cache that cannot be written` (2 tests), `M › a cache whose program cannot run`, `M › a program that changed` (7 tests); `M › compiler › the table › a compile the table holds starts no process` |

## Indexing

The suite is `Tolk.Indexing` (`codegen/indexing/`), written `IX` below.
`IX › apply_movement_op › indexes each movement as its golden states` holds
tinygrad's index of each movement on hand-built cases
(`movement_<case>.golden`), and the other tests of `IX › apply_movement_op`
state, per kind of movement over generated shapes (empty axes included), that
the index reads the element the movement places there (`Tensors`, the
`Interpreter`) and that the indices of two movements compose. The programs
whose ranges and stages tinygrad decides in `codegen/rangeify.py` are in the
Rangeify suite, written `RA` below.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: runtime/test_rangeify.py::TestDoubleMatmul::test_double_matmul | two matmuls in a row | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › double_matmul_kernels.golden`; the numbers are the executor's (`tolk.engine`) |
| tinygrad: runtime/test_rangeify.py::TestRangeifyAssign::test_assign_permuted | an assign through a permute | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › assign_permuted_kernels.golden`; `RA › get_kernel_graph › writes what its tensor graph writes › for each recorded program` (row `assign_permuted`) |
| tinygrad: runtime/test_rangeify.py::TestRangeifyEdgeCase::test_value_index_variable | an index of a value by a scalar, padded or not, reads the element it selects | `RA › get_kernel_graph › elements › an index of a value by scalars reads the element they select` (4 rows, by constants: a variable bound to a value indexes as the constant) |
| tinygrad: runtime/test_rangeify.py::TestRangeifyEdgeCase::test_variable_stack_data | a stack of variables used as data gets ranges | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › variable_stack_kernels.golden` |
| tinygrad: runtime/test_rangeify.py::TestRangeifyEdgeCase::test_variable_data_and_shape | a variable read as data and as a size | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › variable_data_and_shape_kernels.golden` |
| tinygrad: runtime/test_rangeify.py::TestRangeifyEdgeCase::test_matmul_relu_cat | a matmul concatenated to a buffer | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › matmul_relu_cat_kernels.golden` |
| tinygrad: runtime/test_rangeify.py::TestRangeifyEdgeCase::test_multi_gather | two gathers of one table, a stage placed on a device | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › two_gathers_kernels.golden` |
| tinygrad: runtime/test_assign.py::TestAssign::test_assign_double_diamond_reduce | each store reads through a sum what the other overwrites | D160: no stage; a cycle that one copy breaks, the program `assign_double_diamond`, which tinygrad refuses, its schedule, linear and values; `RA › get_kernel_graph › stores that read their destination › a value whose destination another store reads runs after it` |
| tinygrad: runtime/test_custom_kernel.py (the kernels' sources) | a source of a kernel given as code is stored, and stays | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › custom_kernel_kernels.golden` |
| tinygrad: null/test_schedule.py::TestSchedule::test_basic_binop_fusion_deep, test_binop_permute_fusion, test_reduce_permute_binop_fusion, test_diamond_folded, test_fold_double_unary, test_push_permute_through_reshape, test_children_dont_push, test_shrink_fuse, test_reduce_permute_nofuse, test_multistage_reduce, test_two_sum, test_contiguous_add | what these programs store whole | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states ›` `elementwise_three`, `mulacc`, `binop_reshape`, `binop_permute`, `reduce_reshape_binop`, `reduce_permute_binop`, `shared_sum`, `reduce_unary`, `permute_through_reshape`, `children_dont_push`, `shrink_fuse`, `reduce_permute_nofuse`, `multistage_reduce`, `two_consumers`, `contiguous_add`, `reduce_shrink` (`_kernels.golden`) and `RA › get_kernel_graph › writes what its tensor graph writes › for each recorded program` on each |
| tinygrad: null/test_schedule.py::TestSchedule::test_layernorm_onelayer_fusion, test_argmax, null/test_schedule.py::TestSwizzle::test_argmax_one_kernel, null/test_schedule.py::TestSchedule::test_conv2d, test_resnet_block | pads under reductions, norms, argmax, convolutions | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › pad_reduce`, `layernorm`, `standardize`, `rmsnorm`, `argmax`, `conv`, `conv_bn_relu` (`_kernels.golden`); the kernel counts are Rangeify's section |
| tinygrad: null/test_schedule.py (the other kernel-count tests of TestSchedule, TestContiguous, TestSimpleSchedule, TestFusionOp, TestBufferView, runtime/test_schedule.py::TestLimitBufs, TestCopyFolding) | kernel counts of the whole scheduler | dropped here: Rangeify's section (L6) |
| tinygrad: null/test_arange.py, runtime/test_arange.py | aranges, gathers and embeddings compile to few operations | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › arange`, `embedding`, `gather`, `two_gathers`, `cumsum`, `triu` (`_kernels.golden`); the operation counts are Simplify's and Codegen's sections |
| tinygrad: runtime/test_arange.py::TestIndexing::test_index_collapse_float_idx, test_index_collapse_cast_wraps | a selection by a float equality or comparison, and by an equality under a cast that wraps, is not solved for the range | D24: `Tolk.Simplify › pm_reduce_collapse › a float x + y < c is left, where moving y rounds`, `Tolk.Simplify › pm_load_collapse › x + y <> c under a narrowing cast keeps its value` |
| tinygrad: runtime/test_arange.py::TestIndexing::test_index_collapse_no_valid_lane | a selection that no lane takes, summed or read, is 0 | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › select_no_lane_kernels.golden`, `select_no_lane_rows_kernels.golden`; `SC › create_schedule › orders each recorded kernel graph as its golden states › select_no_lane_schedule.golden`, `select_one_lane_schedule.golden`, `select_no_lane_rows_schedule.golden`; the values: `EN › link and run › each recorded program writes what its tensors compute › select_no_lane`, and `select_one_lane`, `select_no_lane_rows` (D172) |
| tinygrad: external/external_test_schedule_scaling.py | scheduling time grows linearly | dropped: a timing benchmark |
| tinygrad: external/external_uop_gc.py (`apply_movement_op.cache_clear`) | the cache of indices releases its graphs | dropped: tinygrad's `functools.cache`; `Indexing.memo` keeps its graphs until the memo itself is dropped, which no test observes; `IX › apply_movement_op › with a memo, each index is the one without it, at a first call and a repeat` states what a memo gives |

## Allreduce

No module: `codegen/allreduce.py` is part of the multi-device rewrite, which
the README's Exclusions leave out (no consumer). Every row is dropped for that
reason.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_allreduce.py::TestRingAllReduce::test_schedule_ring, test_schedule_naive | the copies of a ring and a naive allreduce | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: codegen/allreduce.py, the hierarchical branch of `handle_allreduce` (no upstream test) | a hierarchical allreduce to one device | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: null/test_allreduce.py::TestAllreduceCast (3 tests) | `ALLREDUCE_CAST` keeps 16-bit copies | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: null/test_multitensor.py::TestMultiRamUsage::test_multi_layer_allreduce, test_allreduce_cast_dtype_memory | memory of allreduces | dropped: the multi-device rewrite is excluded (README) |

## Support_memory

tolk has no allocator of addresses: the memory planner places its buffers
largest first between those whose lives meet (D477), so tinygrad's
`TLSFAllocator` and its tests have no counterpart.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: external/external_test_tlsf.py::TestTLSFAllocator::test_basic_alloc_free | blocks in address order, a freed one handed out again | dropped: no allocator of addresses (D477) |
| tinygrad: external/external_test_tlsf.py::TestTLSFAllocator::test_merge_blocks | freed neighbours merge | dropped: no allocator of addresses (D477) |
| tinygrad: external/external_test_tlsf.py::TestTLSFAllocator::test_split_blocks | a freed block splits | dropped: no allocator of addresses (D477) |
| tinygrad: external/external_test_tlsf.py::TestTLSFAllocator::test_out_of_memory | `MemoryError` past the range | dropped: no allocator of addresses (D477) |
| tinygrad: external/external_test_tlsf.py::TestTLSFAllocator::test_fragmentation_handling | freeing alternate blocks | dropped: no allocator of addresses (D477) |
| tinygrad: external/external_test_tlsf.py::TestTLSFAllocator::test_block_size_alignment | blocks of 20 and 35 addresses start at multiples of 16 | dropped: no allocator of addresses (D477) |
| tinygrad: external/external_test_tlsf.py::TestTLSFAllocator::test_custom_start_address, test_block_tracking | a base address, the block table | dropped: no allocator of addresses (D477) |
| tinygrad: external/external_fuzz_tlsf.py | random allocations and frees never corrupt each other's bytes | dropped: no allocator of addresses (D477) |

## Memory

The suite is `Tolk.Memory` (`codegen/memory/`), written `ME` below.
`ME › memory_plan_rewrite › plans each recorded schedule as its golden
states` holds tinygrad's plans of schedules (`<case>_planned.golden`, its
arenas numbered as tinygrad's), whose `ALLOC`s are planned and whose buffers
are held: the schedules of tinygrad's `test_memory_planner.py`, random ones,
and those `create_linear` plans for `Tensor` programs on CPU devices. `ME ›
memory_plan_rewrite › a recorded plan's arenas take no more bytes than
tinygrad's` holds each recorded plan to at most tinygrad's arenas (D477).
Over generated schedules on one or two devices, the props of `ME ›
memory_plan_rewrite` state that held buffers stay; that each device has one
arena of bytes, copies' buffers and the others' alike, as large as its
buffers reach; that buffers are placed where the interface's rule puts them
(a reference placement, exact offsets); that buffers whose lives meet share
no byte, a call that views a buffer (a shrink, a reshape, a bitcast or an
after) taking it; and that a planned buffer is its arena's bytes from its
phase past its place, viewed as its type.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_memory_planner.py::TestMemoryPlanner::test_simple_buffer, test_simple_pinned, test_all_pinned | live buffers never overlap; held buffers stay | `ME › memory_plan_rewrite › plans each recorded schedule as its golden states › simple_planned.golden`, `some_held_planned.golden`, `all_held_planned.golden`; `ME › memory_plan_rewrite › a schedule of held buffers only is itself`; `› a held buffer stays`, `› buffers whose lives meet share no byte` |
| tinygrad: null/test_memory_planner.py::TestMemoryPlanner::test_simple_buffer_offset, test_buffer_offset, test_buffer_offset2, test_all_offsets_of_one | buffers passed again by later calls (their `base=` aliases the same buffer) | `ME › memory_plan_rewrite › plans each recorded schedule as its golden states › reused_planned.golden`; the props of `ME › memory_plan_rewrite` (generated calls pass a buffer again) |
| tinygrad: null/test_memory_planner.py::TestMemoryPlanner::test_very_small_buffers | buffers under a block | `ME › memory_plan_rewrite › plans each recorded schedule as its golden states › very_small_planned.golden` |
| tinygrad: null/test_memory_planner.py::TestMemoryPlanner::test_very_big_buffers | buffers of 2^64 and 2^128 bytes | `ME › memory_plan_rewrite › plans each recorded schedule as its golden states › big_planned.golden` (up to 2^50 elements); sizes past OCaml's `int` are dropped: storage sizes are `int` |
| tinygrad: null/test_memory_planner.py::TestMemoryPlanner::test_copy_bufs_separate_from_compute, test_copy_bufs_reuse_among_copies, test_compute_bufs_reuse_among_compute | copies and other calls use arenas of their own, each shared within its kind | replaced by one arena per device, copies' and kernels' alike (D41): `ME › memory_plan_rewrite › plans each recorded schedule as its golden states › copy_apart_from_compute_planned.golden`, `copies_share_planned.golden`, `computes_share_planned.golden`, kept as a `.tolk` (D41); `ME › memory_plan_rewrite › a copy's buffer and a call's of one device share bytes once their lives are apart`; `› each device has one arena of bytes` |
| tinygrad: null/test_memory_planner.py::TestMemoryPlanner::test_multiple_copy_bufs_with_offsets, test_copy_bufs_pinned_mixed | | `ME › memory_plan_rewrite › plans each recorded schedule as its golden states › copies_held_mixed_planned.golden`; the props of `ME › memory_plan_rewrite` |
| tinygrad: null/test_memory_planner.py::TestMemoryPlanner::test_deferred_copy_frees_chain | a copy's buffer lives on after its last call | replaced by a copy's buffer free from the call after its last (D41): `ME › memory_plan_rewrite › plans each recorded schedule as its golden states › copy_chain_planned.golden`, kept as a `.tolk` (D41); `ME › memory_plan_rewrite › a copy's buffer is free from the call after its last`; `› buffers whose lives meet share no byte` |
| tinygrad: codegen/memory.py `_collect_bufs` (no test) | a call takes the storage its sources are or view | `ME › memory_plan_rewrite ›` "a buffer a call views is planned", "a buffer viewed after another's life is not placed over it"; `› buffers whose lives meet share no byte` (covers "a buffer a call shrinks is planned", and reshapes, bitcasts and names after a store); `ME › taken › is the storage a loop's calls pass or view, once, in order`; `Tolk_engine › link and run › a buffer a range writes through a view is not placed over another` |
| tinygrad: codegen/memory.py `_can_plan` (no test) | only an `ALLOC` on a device is planned | `ME › memory_plan_rewrite › a held buffer stays`, `› an allocation on no device stays` |
| tinygrad: codegen/memory.py `_can_plan` on CL and WEBGPU devices | no plan on devices without views | dropped: those devices are excluded (README Exclusions); a disk is `ME › memory_plan_rewrite › plans each recorded schedule as its golden states › disk_planned.golden` and `ME › memory_plan_rewrite › a schedule on a disk is itself` |

## Device

The suite is `Tolk.Device` (`device/`), written `DV` below.
`renderers.golden` holds `select_renderer` for 36 DEV settings, each
device and each architecture the device reports (its own and none): the target
it renders for, which the suite gives `Device.renderer`, and the renderer it
picks, the error of a target that names a renderer the device lacks (which
tolk gives without tinygrad's suggestion of a misspelling), or the failure of the renderer itself, whose text
is the renderer's own. A device lists the renderers of its `Compiled` that
tolk ports. The test that two domains share a renderer cannot run under
mutation testing, which forks.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_device.py::TestDevice::test_nonexistent_renderer | `CPU:TYPO` has no renderer; `CPU:CLANGJIT` suggests `CLANG` | `DV › renderer › is each target's renderer or error as its golden states › renderers.golden` (`dev=CPU:TYPO`, `dev=CPU:CLANGJIT`, and a misspelling for each device) (its row `dev=AMD:HIPP` refuses a renderer the device lacks). The suggestion is dropped (README exclusions): the suite compares tinygrad's error without it |
| tinygrad: null/test_device.py::TestDevVar::test_dev_arch_override | an arch in DEV reaches the renderer | `renderers.golden` (`dev=::gfx942`, `dev=CUDA::sm_75`, ...), each row's target given to `Device.renderer`; `DV › renderer › is made for the target it is given` (the NULL device of the test is excluded) |
| tinygrad: null/test_device.py::TestDevVar::test_select_renderer | a renderer is made from a target alone, once, and a device without renderers is refused | `DV › renderer ›` "is made for the target it is given", "is made once for each target, whatever the order of the calls", "raises on a name that is no device, naming it"; `renderers.golden` (`dev=CPU:TYPO`) |
| tinygrad: null/test_device.py::TestDevice::test_env_online | the renderer follows DEV within a context, and is remembered | dropped: there is no DEV (D95); `DV › renderer › is made once for each target, whatever the order of the calls`; `DV › renderer › is made once for a target that two domains ask for concurrently` |
| tinygrad: null/test_device.py::TestDevice::test_env_overwrite_default_compiler | `DEV=CPU:LLVM`, `AMD:LLVM` pick another compiler | dropped: the LLVM renderers are excluded (README); `renderers.golden` pins that `CPU:LLVM` has no renderer and `CPU:CLANG` and `AMD:HIP` pick theirs |
| tinygrad: null/test_device.py::TestDevice::test_compiler_autodetect_fallback | a renderer that fails to make gives way to the next | dropped here: each device has one ported renderer, so there is no fallback, and `select_first_inited` is not ported (README exclusions). A failing renderer's own message is the rows `dev=CPU::sparc,v9` of `DV › renderer › is each target's renderer or error as its golden states › renderers.golden` |
| tinygrad: null/test_device.py::TestDevice::test_old_renderer_env_raises | `CPU_LLVM=1` is refused | dropped: the `{DEV}_{RENDERER}` migration check is not ported (README exclusions) |
| tinygrad: null/test_device.py::TestDevice::test_canonicalize, test_lowercase_canonicalizes | `cpu`, `CL:0` and `disk:...` canonicalize | `DV › renderer › raises on a name that is no device, naming it`: tolk never parses a name, and refuses `cpu`, `CPU:0` and `DISK:...` |
| tinygrad: null/test_device.py::TestDevice::test_getitem_not_exist | `Device["TYPO"]` fails | `DV › renderer › raises on a name that is no device, naming it` |
| tinygrad: null/test_device.py::TestDevice::test_nonexistent_iface, test_dev_id_out_of_range, test_old_device_env_raises, test_set_device_default_raises, test_dev_contextvar | interfaces, device indices, `Device.DEFAULT` | dropped: opening devices is rig's, and there is no default device (D3) |
| tinygrad: null/test_device.py::TestCompiler (3 tests) | the compiler cache | Renderer's section (`R › Compiler`) |
| tinygrad: null/test_device.py::TestRunAsModule::test_module_runs | `enumerate_devices_str` | dropped: not ported (README exclusions) |
| tinygrad: `test/helpers.py` `eval_uop`, test/amd/hw/*.py (`dev.runtime(TinyELF.from_program(prg))`, hand-made `TinyELF`) | loading a program | dropped: loading is rig's (D3) |

### Rows other sections left to Device's

| Source | Behaviour | Outcome |
|---|---|---|
| Helpers: tinygrad null/test_device.py::TestDevVar::test_dev_arch_override, TestDevice::test_nonexistent_renderer | | this section's rows for the same tests |
| Helpers: tinygrad null/test_device.py::TestCompiler (3 tests) | the compiler cache | Renderer's section: `Compiler` is `Renderer.Compiler` |
| Ops: tinygrad null/test_tensor_uop_mixin.py::TestUOpEmpty::test_empty_like_sharded_to_single_device, test_empty_direct_singleton_tuple_device | a one-device tuple canonicalizes | dropped: devices are named, never canonicalized (D6); rune names them |

## Worker

The suite is `Tolk.Worker` (`engine/worker/`), written `WK` below.
`WK › law` states `map f l = List.map f l` over generated functions and
lists under PARALLEL -1, 0, 1, 2, 3 and 8. The other groups pin the budget,
nesting, failure and settings clauses of the interface. Tests make
applications meet, so that they run at once on distinct domains, and count
the applications running at once. `WK › compiling` compiles the Clang kernels
of `Compiler_cpu`'s `kernels.golden` on domains and serially. Every test but
two spawns domains, and OCaml refuses `Unix.fork` in a process that has, so
mutation testing arms each of `worker.ml`'s mutants in a process of its own
(`--arm`). Every group bounds its tests at 30 s, so the four mutants whose
calls never return fail. One mutant survives, equivalent: `j < i` as `<=` in
`fail`, since each index fails at most once.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: engine/worker.py `get_worker_pool` (no test) | `PARALLEL=0` gives no pool, so the caller compiles | `WK › domains › applies every element on the calling domain under › PARALLEL=-1`, `PARALLEL=0`, `PARALLEL=1` |
| tinygrad: engine/worker.py `get_worker_pool` (no test) | a daemon worker makes no pool of its own | `WK › nesting › a call from f while the outer call holds every domain stays on f's`, `calls from f compute List.map and share the budget` |
| tinygrad: engine/worker.py `Pool(PARALLEL.value, ...)` (no test) | at most PARALLEL workers | `WK › domains › runs at most PARALLEL applications at once under`, `works on the calling domain alone when no domain is free`, `holds at most one domain fewer than its elements`, `gives its domains back when it returns or raises`, `computes List.map with PARALLEL above the runtime's domain limit` |
| tinygrad: engine/worker.py `_init_worker`, `_without_main`, `_spawnv_passfds`, `BEAM_MAX_TASKS_PER_CHILD`, `terminate_worker_pool` (no test) | worker processes' context, SIGINT, recycling and teardown | dropped: compilation workers are domains that live for one call (D5) |
| tinygrad: `codegen/compile.py` `lower_and_compile`, `codegen/opt/search.py` `beam_search` (`pool.imap_unordered` over indexed tasks) | results placed by task index | `WK › law › map f l is List.map f l`, `keeps the order of l when later elements finish first`, `applies f once to each element under`; `WK › compiling › compiles Clang kernels to the binaries of a serial compilation` |
| tinygrad: a worker process's `Context` (`helpers.py` `Context`) | a worker's overrides stay in its process | `WK › settings › a setting bound in an application is seen by it alone`, `applications building nodes keep their own CHECK_OOB` |
| tinygrad: `null/test_viz.py` `save_viz` (`PARALLEL=0`) | their suites compile in process | dropped: they pin nothing of the pool |

## Multi

No module: `codegen/multi.py` is the multi-device rewrite, which the README's
Exclusions leave out (no consumer), with the in-kernel shards that codegen
resolves with it. Every row is dropped for that reason; D73 keeps no sharded clause.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_multitensor.py (every class) | sharding, operations on shards, copies across devices, allreduces, memory per device | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: runtime/test_multitensor.py (every class) | the same, run on CPU devices | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: null/test_multitensor.py::TestMultiAxis::test_mselect_ends_device_range; runtime/test_multitensor.py::Test2DShard::test_2d_shard_elementwise_movement; runtime/test_multitensor.py::TestMultiTensor::test_assign_shard_reads_flipped_self, test_copy_deviceless_value, test_add_shards_of_different_ranks, test_add_reversed_shard_coordinate, test_assign_reversed_shard_coordinate, test_precompiled_symbolic_allreduce, test_multitensor_jit_input_view, test_full_like_on_shard_no_buffer | a device range ends at its selection; shards reversed, of two axes and of other ranks | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: runtime/test_custom_kernel.py::TestCustomKernelSharded::test_device_number_arg | a kernel's device range is its device's number | dropped: `AxisType.DEVICE` is excluded (README) |
| tinygrad: null/test_allreduce.py::TestAllreduceCast (3 tests) | a sum of a half or bfloat16 cast up crosses the devices in 16 bits | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: codegen/multi.py `lower_broadcast_copy`, `reshape_multi`, `store_value_multi`, `copy_multi`, `index_multi` (no upstream test) | departures of the multi-device rewrite | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: runtime/test_custom_kernel.py::TestUnshardIndex, TestUnshardAlu, TestUnshardStore | in-kernel shards of a hand-written kernel | dropped: the multi-device rewrite, which resolves them, is excluded (README) |
| tinygrad: runtime/test_custom_kernel.py::test_sharded_add_one; runtime/test_function.py multi-device custom kernels | a custom kernel on shards | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: runtime/test_assign.py::TestMultiAssign (12 tests) | stores into sharded values | dropped: the multi-device rewrite is excluded (README) |

## Prepare

The suite is `Tolk.Prepare` (`codegen/prepare/`), written `PR` below.
`PR › prepare_rangeify › prepares each recorded program as its golden states`
holds what tinygrad's `prepare_rangeify`
makes of the graph that scheduling a `Tensor` program on the CPU hands it, and
of hand-built graphs for the rules no program reaches
(`<name>_prepared.golden`), compared up to the numbers of the storage it makes
(`Uops.numbered_like`). `PR › prepare_rangeify › keeps what each recorded
program writes` states that each evaluable graph writes the same into its
parameters and buffers before and after (`Tensors`); call-local storage is
scratch. `PR › sequence › keeps what each recorded program writes` states the
same of `sequence`. `PR › pm_mops › an index of movements reads the element
they move` states that an index of a chain of movements, rewritten, reads the
element they place there, and `PR › contiguous_view`'s two laws that a view found is exactly a run of
its storage and that shrinks and permutes are found exactly when they are one.
The other groups state one rule each.

One mutant of `prepare.ml` survives, equivalent: `ns > os` as `>=` in the
bitcast expansion (equal sizes return before).

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: runtime/test_assign.py::TestAssign::test_post_permuted_assignment, test_post_flipped_assignment, test_post_flipped_assignment_axis1, test_post_reshape_assignment | a value that reads its destination through a permute or flip is materialised first; through a reshape it is not | preparation leaves it to rangeify, which stages a store's value that reads its destination at another index: `PR › prepare_rangeify › recorded ›` `assign_permuted_self_prepared.golden`, `assign_flipped_self_prepared.golden`, `assign_reshaped_self_prepared.golden`, their values, `hazard_behind_other_after_prepared.golden`, `flip_of_other_prepared.golden`; the stage: `SC › create_schedule › orders each recorded kernel graph as its golden states › assign_permuted_self_schedule.golden`, `EN › link and run › each recorded program writes what its tensors compute › assign_permuted_self` |
| tinygrad: runtime/test_assign.py::TestAssign::test_overlapping_shrink_assignment_forward, test_overlapping_shrink_assignment_reverse, test_overlapping_shrink_assignment_pending, test_nonoverlapping_shrink_assignment | a shrunk destination read through another shrink is materialised | in rangeify, as above; preparation: `assign_shifted_self_prepared.golden`, `assign_disjoint_self_prepared.golden`, `assign_shrunk_self_prepared.golden`, `assign_shrunk_in_place_prepared.golden` (the destination's own shrink is safe), `assign_overlapping_shrink_pending_prepared.golden`, their values |
| tinygrad: runtime/test_assign.py::TestAssign::test_flipped_assignment_from_self, test_add_row_from_self, test_roll_assignment_from_self | a store whose value reads its destination at other indices, a flip, a row and a roll of it, writes the old values | `SC › create_schedule › orders each recorded kernel graph as its golden states › assign_flipped_from_self_schedule.golden`, `add_row_from_self_schedule.golden`, `roll_from_self_schedule.golden` (the value staged, a kernel of its own); `SC › create_schedule › runs each recorded kernel graph's kernels in an order that writes what the graph does`, `EN › link and run › each recorded program writes what its tensors compute › <name>` for each |
| tinygrad: runtime/test_assign.py::TestAssign::test_assign_slice_add (its kernel count) | `x[0] += 1`, repeated, stores each in place, a kernel each | `add_at_first_twice_prepared.golden`, whose stores read their destination's shrink and copy nothing |
| tinygrad: runtime/test_assign.py::TestAssign::test_assign_bitcast, test_assign_bitcast_unrealized, test_assign_double_bitcast, test_assign_shrink_then_bitcast, test_assign_bitcast_different_size | a store into a bitcast stores the value bitcast | `assign_bitcast_prepared.golden`, `assign_double_bitcast_prepared.golden`, `assign_shrink_then_bitcast_prepared.golden`, `assign_bitcast_wider_prepared.golden`, their values; `PR › prepare_rangeify › from the leaves up › a store into a bitcast of storage stores the value bitcast` |
| tinygrad: runtime/test_setitem.py::TestAssignBitcast::test_setitem_through_bitcast | a slice stored through a bitcast view | dropped: the `Tensor` surface (`tensor.py`'s setitem); a store into a bitcast is the row above's |
| tinygrad: runtime/test_assign.py::TestAssign::test_assign_cross_device, test_assign_temporary_copy_reshape | a store across devices is the copy | `assign_cross_device_prepared.golden`, `copy_into_storage_prepared.golden`, their values; `PR › … › a copy to another device than its destination's is stored first` |
| tinygrad: runtime/test_assign.py::TestAssign::test_assign_shape_broadcast_2d | | `assign_broadcast_prepared.golden`, its value |
| tinygrad: runtime/test_after.py::TestAfterCounterexamples::test_store_broadcasts_value_to_target; runtime/test_custom_kernel.py::TestCustomKernel::test_store_value_broadcasts_to_target; runtime/test_assign.py::TestAssign::test_write_broadcast_leading_ones; runtime/test_setitem.py::TestSetitem::test_setitem_tensor_indexing_broadcast | a stored value broadcasts to its target's shape, leading axes of one dropped, and the target never to the value's | `Tolk.Shape › storage › store broadcasts its value to the target, a missing or leading axis of one included`; the `Tensor` surface's setitem is dropped, the frontend is nx |
| tinygrad: runtime/test_after.py::TestAfterInvalidStore::test_expand_view_invalid_assign_raises; runtime/test_assign.py::TestAssign::test_overlapping_unfold_assignment | a store through a broadcast or overlapping windows is refused | `PR › prepare_rangeify › broadcast stores › a store through a broadcast, or a view of one, is refused` (rows "a store of Invalid", "overlapping windows") |
| tinygrad: runtime/test_assign.py::TestAssign::test_disk_assignment | | `assign_to_disk_1_prepared.golden` |
| tinygrad: runtime/test_assign.py::TestAssign::test_assign_deviceless_const | | `assign_deviceless_const_prepared.golden`, its value |
| tinygrad: runtime/test_assign.py::TestAssign::test_nested_after_contiguous_store, test_assign_from_alias | a store of a storage's own contents into itself | `assign_own_contents_prepared.golden` |
| tinygrad: runtime/test_assign.py::TestAssignOrdering::test_assign_to_function_output, test_nested_function_assign | | `assign_to_function_output_prepared.golden`, `inline_function_prepared.golden`, their values |
| tinygrad: runtime/test_assign.py, the other tests of TestAssign, and TestAssignOrdering, TestAssignToUnrealizedView, TestPartialAssignToSharedBuffer, TestAfterCachePatterns | the order of stores and reads, and kernel counts | dropped here: the order is the schedule's, the counts Rangeify's section; `assign_twice_prepared.golden`, `store_ordered_before_prepared.golden`, `placed_after_read_prepared.golden` hold the preparation of such graphs |
| tinygrad: runtime/test_assign.py::TestAssignOrdering::test_war_reader_already_depends_on_write | tinygrad refuses a kernel that reads a state as it was and waits for its overwrite | D160: tolk reads a copy, `SC › create_schedule › a kernel that waits for the overwrite of a state it reads reads it` and `read_overwritten_through`'s values, the kind tinygrad's TODO states as `[2, 4, 15]` |
| tinygrad: runtime/test_assign.py::TestAssignOrdering::test_war_reader_of_disjoint_slice | | dropped: an expected failure in tinygrad; D160's copy of the whole state reads it as it was |
| tinygrad: runtime/test_assign.py::TestMultiAssign (12 tests) | stores into sharded values | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: runtime/test_setitem.py::TestSetitem::test_setitem_reshape_only_view, runtime/test_assign.py::TestAssign::test_assign_reshape | a store through a reshape of the destination | dropped: the `Tensor` surface (`tensor.py`'s reshape of an assign's target), the frontend is nx |
| tinygrad: null/test_assign.py (4 tests) | kernel counts | dropped here: Rangeify's section; `setitem_prepared.golden`, `setitem_tensor_prepared.golden` hold the preparation |
| tinygrad: null/test_schedule.py::TestSchedule::test_zero_size, null/test_schedule.py::TestView::test_zero_size_alt, null/test_schedule.py::TestSchedule::test_zero_size_assign, test_zero_size_children | empty values | `sum_of_nothing_prepared.golden`, `max_of_nothing_prepared.golden`, `add_nothing_prepared.golden`; `PR › … › a value with an empty axis is zero` |
| tinygrad: null/test_schedule.py::TestSchedule::test_detach_assign, test_contiguous_backward_assign | the export drops a gradient's markers | dropped: the `Tensor` surface (`tensor.py` `pm_export`); tolk's caller gives a graph without them, which `Spec.tensor` requires; the graphs they leave: `detach_prepared.golden`, `contiguous_backward_prepared.golden` |
| tinygrad: null/test_schedule.py::TestCopyFolding::test_forward_call_outputs_reshaped, runtime/test_function.py::TestFunctionTuple::test_inlined_2d_output_fuses | an output that reshapes a value computed into new storage is computed in place | `PR › prepare_rangeify › outputs › a value computed into new storage of other axes is placed there`, `alias_of_placed_prepared.golden` |
| tinygrad: runtime/test_custom_kernel.py::TestCustomKernel::test_store_through_returned_output, test_partial_store_into_value, test_flipped_store_into_value | an inlined call that stores a part or a flip of its output leaves the rest, in the view's order | `PR › prepare_rangeify › inline calls › what an inline call stores through a view of new storage is read there` (2 rows); a second store through a returned state: D473's tests of writes over states |
| tinygrad: null/test_custom_kernel.py::TestCustomKernel::test_zero_offset_shrink | leading rows reach a kernel in place, and a corner of them through a copy | `PR › prepare_rangeify › calls compiled on their own ›` the rows from the storage's start and `columns of storage stay a view of it`; `SC › create_linear_with_vars › calls of views › a call reads leading rows in place, and a corner of them through a copy`; the values: `Tolk.Launch › … › a call reads a view of storage at its elements` |
| tinygrad: runtime/test_setitem.py::TestSetitemInto::test_setitem_slice_assign_from_other_device, test_setitem_symbolic_slice_assign_from_other_device, runtime/test_assign.py::TestAssign::test_assign_slice_cross_device | a copy stored into a slice lands in it; through a symbolic slice, in storage of its own first | `PR › … › a copy stored into a run of storage on its device is stored there` (3 rows); `SC › create_linear_with_vars › copies between devices` |
| tinygrad: null/test_schedule.py::TestSchedule::test_dedup_assign | two equal stores into one storage, which tinygrad makes one | D250: two stores, two states; `PR › … › two equal stores into one storage are two states`, `SC › create_linear_with_vars › writes over states › a loop given two states of one value reads the older as it was` |
| tinygrad: null/test_schedule.py::TestSimpleSchedule::test_reduce_doesnt_split and the split tests | large reductions over few outputs split in two | `split_sum_prepared.golden`, `split_rows_prepared.golden`, `split_max_prepared.golden`, `split_expanded_prepared.golden` (a broadcast axis is not split), `split_unit_axis_prepared.golden`, `split_prime_prepared.golden` (no divisor), `split_at_threshold_prepared.golden`, `below_threshold_prepared.golden`, `no_split_prepared.golden`; `PR › … ›` "a split reduction keeps its first reduction's output within 2^22 elements", "a split takes the largest divisor from 256 down", "a reduction of a symbolic shape is not split" |
| tinygrad: null/test_schedule.py::TestSchedule::test_split_reduceop_inverse_reshapes | a large reduction between two reshapes that undo each other splits | `split_inverse_reshapes_prepared.golden` |
| tinygrad: null/test_schedule.py::TestContiguous::test_contiguous_buffer, test_double_contiguous_realizes_once, null/test_schedule.py::TestSchedule::test_bitcast_fuses; TestCopyFolding (3 tests) | | `contiguous_of_storage_prepared.golden`, `bitcast_*_prepared.golden`, `copy_*_prepared.golden`, `clone_prepared.golden`; `PR › … › a materialisation of storage is the storage`; their kernel counts are Rangeify's |
| tinygrad: codegen/prepare.py `pm_disk_copy` (no upstream test) | a disk copy reads its view without materialising it | `copy_from_disk_prepared.golden`, `copy_permuted_from_disk_prepared.golden`, `copy_staged_view_from_disk_prepared.golden`, `disk_staged_view_prepared.golden`, `bitcast_on_disk_prepared.golden`; `PR › … › a bitcast copied from a disk is computed after the copy` |
| tinygrad: runtime/test_custom_kernel.py, runtime/test_function.py (inline and precompiled functions) | calls inlined or compiled on their own | `custom_kernel_prepared.golden`, `inline_function_prepared.golden`, `inline_symbolic_prepared.golden`, `precompiled_function_prepared.golden`; `PR › prepare_rangeify › inline calls` (9 tests) |
| tinygrad: runtime/test_range_movement.py::TestGatedIndexMovement (the loads) | a condition an index is valid under, and that a movement's index no longer holds, makes the read 0: through a pad, then a reshape to an axis of one element, an expand or a shrink onto an axis of one element; from inside the index's arithmetic | `PR › pm_mops › an index through a pad and a movement that makes it constant is masked by the pad's condition` (3 rows), `› a condition inside a dropped index's arithmetic masks the read`, `› an index of movements reads the element they move` (its chains hold pads); `CG › index_lanes › a lane that a pad places is zero` |
| tinygrad: runtime/test_range_movement.py::TestGatedIndexMovement::test_gated_tensor_index_valid, test_gated_load_expand, test_gated_load_expand_double_pad, test_gated_load_expand_bool, test_gated_load_reshape, test_gated_load_reshape_indexed_clause, test_gated_load_reshape_nested | a read at a gated index through an expand or a reshape is 0 where the gate is closed, a gate that itself reads storage included | `PR › pm_mops › a read at a gated index is 0 where its gate is closed` (6 rows); an expand that drops the index: `› an index through a pad and a movement that makes it constant is masked by the pad's condition` |
| tinygrad: runtime/test_range_movement.py::TestGatedIndexMovement::test_gated_load_reshape_stack_nested | stacked indices, one under two gates | `PR › pm_mops › a stack of indices masks each of its reads by its own gate` |
| tinygrad: runtime/test_range_movement.py::TestGatedIndexMovement (the stores, test_gated_store_partial_reshape and test_gated_store_reshape_indexed_clause among them) | the same condition gates a store | `PR › pm_mops › a store through a reshape of a gated index is gated` (6 rows); `CG › effects run as often as written › rows stored through a reshape of a guarded index are guarded`, `› elements stored through a reshape of a guarded index are guarded`, whose values are tinygrad's |
| tinygrad: runtime/test_range_movement.py::TestContiguousViewOffsetInvalid::test_expand_shrink_invalid, test_scalar_expand_shrink_invalid | a view of padding alone is no run | `PR › contiguous_view › a row of padding holds no element`, `› an element of padding holds no element` |
| tinygrad: codegen/prepare.py `pm_fold_moved_after`, `OPENPILOT_HACKS`, `FLOAT16` | | dropped: excluded (README) |
| tinygrad: uop/ops.py `contiguous_view` on CL and WEBGPU | no view | dropped: excluded (README) |
| tinygrad: `uop/ops.py` `UOp.contiguous_view` on flips that cancel across a reshape (no upstream test) | a run it does not find: tinygrad HEAD gives `None` for a `(2, 1, 16)` view flipped on axis 0, reshaped to `(2, 16)` and flipped on axis 0 again, which is the identity | `PR › contiguous_view › flips that cancel across a reshape are not found` |
| tinygrad: `uop/ops.py` `UOp.contiguous_view` on a read within one copy of an expanded value (no upstream test) | a run it does not find: tinygrad HEAD gives `None` for a `(1, 2, 4, 2)` view expanded to `(2, 2, 4, 2)`, reshaped to `(32,)` and shrunk to `(6, 9)`, elements 6 to 8 of the storage | `PR › contiguous_view › a read within one copy of an expanded value is not found` |
| tinygrad: `uop/ops.py` `UOp.contiguous_view` on a shrink of a reshape of a shrink (no upstream test) | a run it does not find: tinygrad HEAD gives `None` for a `(3, 3, 3)` view shrunk to `((0, 2), (0, 3), (0, 3))`, reshaped to `(18,)` and shrunk to `(6, 10)`, elements 6 to 9 of the storage | `PR › contiguous_view › a shrink of a reshape of a shrink is not found` |

## Rangeify

The suite is `Tolk.Rangeify` (`codegen/rangeify/`), written `RA` below.
`RA › get_kernel_graph › makes each recorded program's kernel graph as its
golden states` holds the kernel graph tinygrad's `get_kernel_graph` makes of
the graph that scheduling a `Tensor` program on the CPU hands it
(`<program>_kernels.golden`), its kernels included. `RA › get_kernel_graph ›
writes what its tensor graph writes › for each recorded program` states, on
each single-device graph Tensors can run, that running the kernels
(`Kernel_graphs`, each kernel reading its arguments in the states they name)
writes into the function's parameters what the tensor graph does, and `› for a
generated function` the same end to end, through Prepare, on generated
functions. `RA › get_kernel_graph › kernels`, `› storage it makes`, `› calls`
and `› arguments` state over every recorded graph that each kernel carries
kernel information and holds no movements, that each kernel's storage and
ranges are numbered from 0, that calls pass storage, that new storage has a
committed type, and that storage a kernel writes is read after.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: runtime/test_flip.py::TestFlip::test_symbolic_partial_store | a store through a flip of a view whose size is a variable's, from 0, writes the view's elements alone | `RA › get_kernel_graph › writes what its tensor graph writes › for each recorded program › flipped_store`, `› store_into_flipped` (concrete sizes); `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › variable_flipped_store_kernels.golden`, whose store gates its index; the rules are `PR › pm_mops › a store through a padded view of a gated index gates it twice` and `› a store through a selection of an index gates the index` |
| tinygrad: null/test_schedule.py::TestSchedule (the kernel-count tests) | how many kernels a program schedules | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states` (the kernels of each graph), on ports: `arange_sum`, `permute_arange`, `expand_before_cast`, `push_pads_elementwise`, `allow_push_permutes`, `div_collapse`, `reduce_same_size`, `reduce_multiple_paths`, `reduce_ext_reduce_child`, `reduce_expand_child`, `reduce_broadcast_not_recomputed`, `ugly_reduceop_pairing`, `reduce_expand_reduce`, `multireduce_parallel`, `std`, `multireduce_diffops_parallel`, `multimatmul`, `multireduce_push_shrink_chase`, `multireduce_midreduce_nochase`, `partial_fuse`, `pad_reduce_safe`, `pad_reduce_unsafe`, `shrink_pad_unsafe`, `base_change_expand_pad`, `base_change_pad_expand`, `zero_size_children`, `preserve_multistage_reduce`, `clone`; their values |
| tinygrad: null/test_schedule.py::TestSchedule::test_broadcast_full_sum_keepdim | a value plus its full sum is one kernel, its axes kept or not | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › sum_kept_broadcast_kernels.golden`, `sum_all_broadcast_kernels.golden` |
| tinygrad: null/test_schedule.py::TestSchedule::test_staged_reduce_drops_expanded_axis | a sum of an expanded value is staged without the axis | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states › expanded_sum_softmax_kernels.golden`, whose stage holds 32 elements |
| tinygrad: null/test_schedule.py::TestSchedule, the other tests | | dropped here: the realized-buffer, gradient and jit tests are the `Tensor` surface and L8; the Tensor programs above stand for their kernel counts |
| tinygrad: null/test_schedule.py::TestInvalidTensor::test_full_invalid_is_zero_kernels | | `RA › … › full_invalid_kernels.golden` (no kernel); `RA › get_kernel_graph › drops invalid writes › a store of invalid values runs no kernel`; `invalids_read`, `partially_invalid` |
| tinygrad: runtime/test_schedule.py::TestLimitBufs, test_limit_bufs_cat and test_limit_bufs_sum among them | the buffers of one kernel | `many_inputs_kernels.golden`, `many_inputs_limited_kernels.golden`, `many_matrices_limited_kernels.golden`, `many_cubes_limited_kernels.golden`, `many_sums_limited_kernels.golden`, `many_cats_limited_kernels.golden`; `RA › get_kernel_graph › max_kernel_buffers ›` "of 4 keeps each kernel to 4 storages", "at 0 lets one kernel read every storage"; the scaling test is dropped: a timing |
| tinygrad: runtime/test_schedule.py::TestLimitBufs::test_limit_bufs_mixed_device | each kernel takes its own device's cap | dropped: WebGPU's cap is excluded (README) |
| tinygrad: null/test_schedule.py::TestCopyFolding | | `copy_kernels.golden`, `clone_kernels.golden`; the copy kernels' lowering is the schedule's |
| tinygrad: null/test_assign.py (4 tests) | kernel counts of assigns and setitems | `assign`, `assign_permuted`, `assign_double_diamond`, `assigned_read_twice`, `assigned_contiguous`, `stage_of_assigned`, `setitem`, `setitem_tensor`: their kernel graphs and values |
| tinygrad: null/test_multitensor.py::TestBackendMultiTensor::test_shard_invalids_contiguous | one kernel | dropped: the multi-device rewrite is excluded (README) |
| tinygrad: runtime/test_rangeify.py::test_double_matmul, test_assign_permuted, test_variable_stack_data, test_variable_data_and_shape, test_matmul_relu_cat, test_multi_gather | | `double_matmul`, `assign_permuted`, `variable_*`: their kernel graphs; the rest of those programs are Indexing's section |
| tinygrad: runtime/test_rangeify.py, the `*_match` tests (7) | kernel structure after codegen | dropped here: the codegen pipeline's (L4) |
| tinygrad: runtime/test_custom_kernel.py, runtime/test_function.py | custom kernels and functions | `custom_kernel`, `custom_kernel_permuted`, `custom_kernel_in_place`, `custom_kernel_of_views`, `inline_function`, `precompiled_function`, `precompiled_function_1`: their kernel graphs |
| tinygrad: codegen/rangeify.py `SPEC` | | `RA › get_kernel_graph › with Setting.spec at 1 › each recorded program's kernel graph passes Spec.kernel_graph` |
| tinygrad: codegen/rangeify.py `stage_to_store` of a symbolic stage | a symbolic stage | `RA › get_kernel_graph › storage it makes › of a symbolic size holds its greatest size`: as in tinygrad, the stage's size is its greatest, and nothing raises |
| tinygrad: codegen/rangeify.py `buffer_limit`'s WebGPU default | WebGPU's limit | dropped: excluded (README) |
| tinygrad: runtime/test_softmax_fusion.py::TestFuse::test_fuse_softmax_dtype (skipped upstream, "needs RANGEIFY>1") | a row's reductions and their reader in one kernel, values as unfused | D511: rune's `Lower_reduce › rows › a row's reductions are computed in the kernel that reads them` (norms, softmax, argmax at lengths a layout fits) and `Rune.jit on a GPU › rows › a row's reductions and what reads them compile to eager's values` (float32, float16 and bfloat16 rows); tinygrad's 50 elements are past the fit, as the refused lengths 24, 100, 4128 and 8192 are, which keep their kernels (`› a row that does not fit or does not run along memory keeps its kernels`) |

### Rows other sections left to Rangeify's

| Source | Behaviour | Outcome |
|---|---|---|
| Ops: tinygrad `null/test_uop_graph.py::TestConstBufferize` (2 tests) | `pm_const_buffer_folding`: a constant staged over one range or several folds to the constant | `RA › get_kernel_graph › makes each recorded program's kernel graph as its golden states ›` `setitem_column_kernels.golden` (the mask of a setitem into a column, staged over one range) and `setitem_cube_kernels.golden` (into a cube, staged over a range and two constant indices); a constant staged over several live ranges, which tinygrad's test builds by hand, never comes out of scheduling a program, so the rule is pinned where tinygrad's own flow reaches it; the dead-axis cleanup runs first there, as in tinygrad's matcher |

## Schedule

The suite is `Tolk.Schedule` (`codegen/schedule/`), written `SC` below.
`SC › create_linear › schedules each recorded program's function as its golden
states` holds, for each `Tensor` program realized on the CPU, the sink
tinygrad exports (`<program>.golden`) and the planned schedule `create_linear`
makes of its function (`<program>_linear.golden`), compared up to the numbering
of the storage made; `var_vals.golden` holds the variables' values.
`SC › create_schedule › orders each recorded kernel graph as its golden
states` holds each kernel graph tinygrad hands `create_schedule` and the
schedule it returns, and `arguments.golden` holds each graph's scalar
arguments. `SC › create_schedule › runs each recorded kernel graph's kernels
in an order that writes what the graph does` states that running a
schedule's calls in order (`Kernel_graphs.linear_writes`) writes what the
kernel graph does. `SC › create_linear_with_vars › writes what each recorded
program's tensors compute` states the same end to end: the unplanned schedule
of a program writes into its buffers what its tensors compute (Tensors).
`SC › create_linear_with_vars › without a plan, leaves each recorded schedule
to be planned as it plans it` states that `Memory.memory_plan_rewrite` of the
unplanned schedule is the planned one. `SC › create_linear_with_vars › schedules a body once` covers hits,
misses, keys, the `DEBUG` line and domains; the cache tests schedule programs
whose constant no other run used, so they hold in any order and on any rerun.

The values laws leave out custom kernels (the Interpreter does not compile
them) and graphs with calls that are not kernels.
They also leave out `assign_bitcast`: its call passes a buffer and a bitcast of
it as two arguments, one memory that storage keyed by slot cannot alias. The
end-to-end law leaves out programs with variables, whose movements Tensors
does not run. Each program left out is a test that skips with its reason,
checked where a test can check it: a variable read, or a call of a body that
is no kernel.

Coverage of `schedule.ml` is 97.9%. The code no test reaches:

- the defensive refusals of a queued kernel that is not a call and of storage
  without its argument;
- a buffer bound twice in one invocation, and call-local storage without a
  device: rangeify gives every allocation a device, and each is rewritten once;
- a free variable (slot -1) outside a kernel body;
- a call of an already compiled `Program`, which the jit makes;
- a nested call's scalar argument that is not a variable.

The domain tests spawn domains, and OCaml refuses `fork` after that, so mutation
runs with `-e domains`. Of the 72 mutants reached, 69 are killed and 3
survive:

- `op x = Param && addrspace x = Some Alu` as `||`: it also binds a
  nested call's buffer arguments by position. That is observable only when a
  nested call inherits an enclosing scalar at a slot where it passes a buffer,
  which no program tried makes (`precompiled_scalar` passes its scalar).
- the `SPEC` checks turned on by default and off under
  `SPEC=1`: every graph the pipeline builds passes `Spec.tensor`
  (`SC › create_linear_with_vars › with SPEC=1, checks each recorded program and
  schedules it alike`), so the checks are inert, as Rangeify's is.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: null/test_schedule_cache.py::TestScheduleCache::test_bound_variable_var_vals | a bound variable's value | `SC › create_linear_with_vars › gives each recorded program's variables the values its golden states › var_vals.golden` (`variable_shrink`, `variable_reduce`, `variable_two`, `variable_same`, `variable_offset`, `variable_unused`, `precompiled_scalar`) |
| tinygrad: null/test_schedule.py::TestBufferUOp::test_unused_var_not_in_externs | a variable nothing reads is no extern | `variable_unused` in `var_vals.golden` |
| tinygrad: null/test_schedule_cache.py::TestScheduleCache::test_disable_schedule_cache | `SCACHE=0` neither writes nor reads the cache | `SC › create_linear_with_vars › schedules a body once ›` "with SCACHE=0 a body is scheduled each time", "a body scheduled again is found kept"; the profile-event count is dropped, being the profiler's |
| tinygrad: null/test_schedule_cache.py::TestScheduleCache::test_view_offset_not_in_cache_key | slices at other offsets share one schedule | `SC › … › schedules a body once › a view read 16 bytes further is the same body`; D54: a view's parameter keeps its start's phase within 16 bytes, so starts of other phases are other bodies |
| tinygrad: runtime/test_schedule_cache.py::TestScheduleCache::test_bound_variable_reuses_cache | | `SC › … › schedules a body once › a variable bound to another value is the same body` |
| tinygrad: runtime/test_schedule_cache.py::TestScheduleCache::test_simple | a repeated schedule does not grow the cache | `SC › … › schedules a body once ›` "a body scheduled again is found kept", "a hit is the schedule the miss made" |
| tinygrad: runtime/test_schedule_cache.py::TestScheduleCache::test_chained_functions_with_local_allocations_reuse_cache | one body scheduled for three calls | `SC › … › schedules a body once › a function called three times is scheduled once` (tinygrad's `DEBUG=3` lines), `chained_functions`; `SC › … › schedules a body once › call-local storage in other slots is the same body` |
| tinygrad: runtime/test_schedule_cache.py::TestScheduleCache::test_custom_kernel, test_same_custom_function_reuses_cache | | `custom_kernel`: its schedule and linear; the cache key is structural, as the cache tests state |
| tinygrad: runtime/test_schedule_cache.py::TestScheduleCache::test_simple_precompile | | `precompiled_function`; the backward pass is dropped, being the gradient's (L8) |
| tinygrad: null/test_schedule.py, runtime/test_schedule.py (TestSchedule, TestLimitBufs, TestSwizzle, TestView) | kernel counts and realized values | Rangeify's section for the counts; the realized values are the `Tensor` surface (L8) |
| tinygrad: runtime/test_buffer.py | device buffers and their views, a bitcast's the buffer of its source | dropped here: the device runtime's; the schedule's views are `SC › contiguous_mops_to_view` and `copy_view`, `disk_view_to`, `assign_bitcast`; the engine runs a bitcast of storage on that storage (`EN › assign_bitcast stores through a bitcast`) |
| tinygrad: runtime/test_buffer.py::TestBuffer::test_free_cache_reentrant | freeing an allocator's cache frees a buffer that frees another | dropped: the allocators are rig's (README) |
| tinygrad: codegen/__init__.py `create_schedule`'s assertions | a cycle, an effect that is not a call, end, store or After, an end of something else, an argument that is not storage | `SC › create_schedule`; a cycle is cut by a copy (D160), `SC › create_schedule › a schedule copies a state iff its kernels form a cycle` |
| tinygrad: codegen/__init__.py `assert_all_same_devices` | | `SC › create_linear_with_vars › devices › a kernel on buffers of two devices is refused` |
| tinygrad: tensor.py `Tensor.export`'s bind mismatch | two values of one name are each passed by the calls that read them (D177) | `SC › create_linear_with_vars › variables ›` "two variables of one name bound to two values are passed by the calls that read them", "… to one value are one"; `Tolk_engine › link and run › one program launched on several devices computes each device's window at its start` |
| tinygrad: codegen/__init__.py `pm_copy_from_store` | copy kernels become stores | `copy`, `copy_one`, `copy_view`, `disk_to`, `disk_view_to`, `disk_store`: their linears |
| tinygrad: null/test_schedule.py::TestSchedule::test_partial_copy, test_partial_copy_size_1, test_partial_copy_param_view, test_error_on_partial_copy_symbolic | a kernel over a run of storage on another device copies that run, counted in elements of its parameters | `SC › create_linear_with_vars › copies between devices ›` "a kernel's run counts elements of its parameters", "a kernel over a run of a symbolic size is no copy", "a copy of one element stored into filled storage copies into it". `test_partial_copy_no_views`: a device that cannot view a buffer is no raven target |
| tinygrad: null/test_schedule.py::TestSchedule::test_error_on_partial_copy_out_of_bounds, test_error_on_partial_copy_gated | a kernel across devices over a run past its parameter's end, or that skips elements, is refused | `SC › create_linear_with_vars › copies between devices ›` "a kernel over a run past its parameter's end is refused", "a kernel that skips elements of a run is no copy" |
| tinygrad: null/test_export.py::TestExport | an exported function holds no runtime state, equal functions are one, and each variable is an extern | `SC › export ›` "steps over other storage and values export one function", "a body takes the storage it names from around it as an argument"; `J › jit_lower › lowers one drawn capture over other buffers to one schedule`; `EN`'s disk suite, "at another value of its variable reads it back"; `SC › … › schedules a body once ›` each setting |
| tinygrad: null/test_export.py::TestExport::test_exportable, test_same_function | an exported function holds no runtime state, and computations that differ in storage and values alone export one | `SC › export › steps over other storage and values export one function`, `› bindings leaves out a name bound to several values`; the text round trip: `Tolk.Graph › of_string › a graph of any argument reads back as itself` |
| tinygrad: null/test_export.py::TestExport::test_symbolic_extern | a variable's extern is a variable, renders as its slot and refuses a bind | `Tolk.Shape › variables › an extern is a variable that variables list, param_like passes as a parameter and bind refuses`, `O › expr › is e and the slot of an external` |
| tinygrad: null/test_export.py::TestExport::test_symbolic_kernel_arg, test_symbolic_program_shared_across_bindings | a kernel takes a variable as a nameless parameter, so slices under other names and values are one program | `RA › get_kernel_graph › calls › number a kernel's parameters from 0, one for each argument, in each recorded program`; `SC › create_linear_with_vars › variables › kernels that read two names bound to several values alike are one program, whatever order the schedule met the values in` |
| tinygrad: null/test_export.py::TestExport::test_compile_linear_deterministic | a schedule does not depend on the slots other work took | `SC › … › schedules a body once › storage numbered in another counter state is the same body` |
| tinygrad: null/test_export.py::TestExport::test_linear_cache_isolation, test_compile_cache_schedule_config | a setting that changes a schedule is in its key, and `SCACHE=0` writes nothing | `SC › … › schedules a body once ›` "a body scheduled under one setting is scheduled again under another", "with SCACHE=0 a body is scheduled each time" |
| tinygrad: runtime/test_call.py::TestCallSchedule::test_shared_buffer_across_call_bodies, test_bound_var_in_body_not_rebound_by_slot | a buffer a call's body names is one storage across calls, and a variable it binds is not its argument of that slot | `SC › export › a body takes the storage it names from around it as an argument`; `SC › create_linear_with_vars › calls' writes › storage a body names from around it is read as the call runs` and `› variables` |
| tinygrad: runtime/test_call.py::TestCall::test_scalar_arg_after_call | a kernel whose scalar argument is ordered after a call runs after it | `SC › create_linear_with_vars › values ordered after effects › a call whose scalar is ordered after another call runs after it, whichever the sink lists first`; the buffer the test reads beside it names its state before that call, so tolk reads the older value (D160) |
| tinygrad: runtime/test_call.py::TestCallSchedule::test_precompile_symbolic_shape_multi_output | a function of a symbolic shape compiled on its own returns two values | `precompiled_symbolic`, its recorded graph, schedule and linear; `EN › link and run › a function of a symbolic shape compiled on its own returns each of its values` |
| tinygrad: runtime/test_call.py::TestCallSchedule::test_deviceless_body_storage_is_banned | storage of no device in a body | D180: tolk gives it its readers' device, `SC › create_linear_with_vars › devices › a stored value of no device lives on each device whose kernels read it` |
| tinygrad: runtime/test_call.py::TestCallSchedule::test_deviceless_call_keeps_grad_fxn | a call without a device keeps its gradient | dropped: differentiation is excluded (README) |
| tinygrad: runtime/test_dtype_weak.py::TestWeakStorageBoundary::test_broadcast_weakint_keeps_width | a broadcast weak integer past 32 bits is stored in 64 | `wide_weak_broadcast`, its recorded graph, schedule, linear and values |
| tinygrad: runtime/test_rangeify.py::TestRangeifyEdgeCase::test_pad_inlined_stage | a pad of a stage inlined in its reader | `pad_inlined_stage`, its recorded graph, schedule, linear and values |
| tinygrad: runtime/test_assign.py::TestAssign::test_overlapping_shrink_assignment_contiguous | a run stored from an overlapping run reads the old values | `assign_shifted_contiguous`, its recorded graph, schedule, linear and values |
| tinygrad: runtime/test_assign.py::TestAssign::test_copy_then_assign | a copy of storage taken before its overwrite holds the old values | `copy_of_overwritten`, its recorded graph, schedule, linear and values |
| tinygrad: runtime/test_schedule.py::TestSchedule::test_setitem_padded_sched | a store of a padded view of its own storage | `assign_padded_self`, its recorded graph, schedule, linear and values |
| tinygrad: runtime/test_schedule.py::TestSchedule::test_setitem_overlapping_slice_temp_size | a slice stored from an overlapping slice stages the slice alone | `setitem_overlapping_slice`, its recorded graph, schedule, linear and values |
| tinygrad: runtime/test_setitem.py::TestSetitem::test_setitem_view_after_assign | an element stored through a view of storage just written | `setitem_after_assign`, its recorded graph, schedule, linear and values |
| tinygrad: codegen/__init__.py `create_schedule`'s linearize (no test pins the order) | ready kernels run breadth first | kept: every recorded schedule; in a schedule made per run, replaced (D183): ready kernels run by their number, one that only frees first, then one that frees what it makes, the order tests of `SC › create_schedule` |
| tinygrad: codegen/prepare.py, a copy stored into storage on its device, or into a run of it | the copy is the store | `SC › create_linear_with_vars › copies between devices` (5 tests), `EN › link and run › a copy stored into rows of a buffer writes them alone` |
| tinygrad: codegen/__init__.py `lower_sink_to_linear`'s `DEBUG` print | | `SC › … › schedules a body once ›` "DEBUG=1 prints only schedules of several kernels", "DEBUG=0 prints nothing", "the time printed is the time scheduling took"; the caller's frame and the node count are the README's row on the `DEBUG` print |
| tinygrad: codegen/__init__.py `SCACHE=2` | the disk cache | dropped: the README's row on the disk half of `SCACHE=2` |
| tinygrad: codegen/__init__.py `SPEC` | | `SC › create_linear_with_vars › with SPEC=1, checks each recorded program and schedules it alike` |

## Hcq2

`HQ` is the `Tolk.Hcq2` suite (`test/codegen/hcq2`). It reads `calls.golden`
and the compiled schedules of the Compile suite's goldens: each call's reading
by `get_call_*`, `get_call_name` and `estimate_uop`.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: codegen/hcq2.py `get_call_arg_uops`, `get_call_kernel_args`, `get_call_outs_ins`, `get_call_name`, `estimate_uop` | what a call does | `HQ › calls › read each call of a recorded schedule as its golden states: its buffers, arguments, writes, reads, name and cost › calls.golden` (the calls of 15 programs), and `HQ › get_call_arg_uops`, `› get_call_kernel_args`, `› get_call_outs_ins`, `› get_call_name`, `› estimate_uop` (20 tests) |
| tinygrad: codegen/hcq2.py `get_call_name`'s `encdec` and `get_call_outs_ins`'s | | dropped: the video decoder queue is excluded |
| tinygrad: codegen/hcq2.py the `HCQInfo` branches of `get_call_outs_ins` and `estimate_uop` | | dropped: a call that submits queues is excluded (README) |
| tinygrad: null/test_call.py::TestCallCodegen::test_compiled_scalar_slots_are_not_call_slots | a compiled program keeps its own variable slots | `HQ › get_call_kernel_args › is the variable a call binds to each name, in the program's order` (a program's variables are read by name, whatever the call's slots) |
| tinygrad: runtime/test_call.py::TestCall::test_named_scalar_is_its_arg | a named scalar parameter takes the call's argument of its slot | `HQ › get_call_kernel_args › is the call's argument in the slot of a scalar parameter`; its run: `EN › link and run › a call's scalar arguments of mixed widths reach its kernel` |
| tinygrad: null/test_hcq2.py::TestHCQ2Schedule::test_exec_barrier_after_native_write, test_copy_kernel_to_host_runs_on_source | a barrier after a native kernel's write, and the queue of a copy to the host | dropped: command queues are not ported (D146) |

## Compile

`CP` is the `Tolk.Compile` suite (`test/codegen/compile`). Its goldens are
schedules of `Tensor` programs realized on the CPU, the schedules
`lower_and_compile` returns, and `calls.golden`, which the Hcq2 suite reads.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: codegen/compile.py `lower_and_compile` | kernels compiled once, in parallel unless one asks for a beam | `CP › lower_and_compile › compiles each recorded schedule as its golden states` (14 goldens), `CP › lower_and_compile` (8 tests), `CP › lower_and_compile with a beam search`, `CP › lower_and_compile in parallel` |
| tinygrad: codegen/compile.py `pm_beam`, `compile_linear`'s `BEAM` | a kernel asking for no beam asks for `BEAM`'s | `JB › JITBEAM unset › a kernel is searched with BEAM's width` |
| tinygrad: engine/realize.py `get_call_kernels`, `track_stats`, `ExecContext`, `exec_*`, `runtime_cache`, `run_linear`, `time_call`, `link_linear`, `capturing` | running a linear | dropped here: the run half is `tolk.engine`'s; its execution is `EN › link and run` |
| tinygrad: codegen/compile.py `pm_validate`; engine/realize.py `exec_validate`, `VALIDATE_WITH_CPU` | | dropped: validation against the CPU is excluded (README) |
| tinygrad: null/test_call.py::TestCallCodegen::test_call_stack_pointer | a custom-function call's arguments in C | dropped here: Cstyle's rendering of `CALL` |
| tinygrad: null/test_call.py (TestCall, TestCallShape, TestCallSchedule, TestArgOrder) | call construction and scheduling | dropped here: `Ops`' `call`/`call_with_outputs` and Schedule's sections |
| tinygrad: runtime/test_custom_kernel.py::TestCustomKernelArgs::test_scalar_arg_any_position, test_scalar_arg_first_other_device | a variable passed before or between a custom kernel's buffers keeps its slot: the program takes its parameters in slot order, and its value is the call's binding | `HQ › calls › read each call of a recorded schedule as its golden states: its buffers, arguments, writes, reads, name and cost › calls.golden › program=custom_kernel_scalar`; `Tolk.Shape › programs › kernel_params is every parameter in slot order, buffers and scalars`; `EN › link and run › custom kernels with variables › a custom kernel takes a variable between its buffers` and `› before its buffers`, on the host and each GPU (the PYTHON device is not ported; another device is) |
| tinygrad: runtime/test_custom_kernel.py::TestCustomKernelArgs::test_unused_arg_then_var | a kernel that ignores a buffer, takes a variable last and reads a variable of its own that the run binds | `EN › link and run › custom kernels with variables › a custom kernel that ignores a buffer takes a variable last and reads its own` |
| tinygrad: runtime/test_custom_kernel.py::TestCustomKernelArgs::test_scalar_arg_past_registers | a scalar among nine parameters, past x86's argument registers | the host entry passes every parameter through its structure (D28), whose slot order `Tolk.Shape › programs › kernel_params is every parameter in slot order, buffers and scalars` draws over twelve slots; past the registers, `CG › programs › a host program runs as a launch of rig's host, with ten scalars past the argument registers` |
| tinygrad: runtime/test_custom_kernel.py::TestCustomKernelArgs::test_scalar_arg_jit_fixed_bind | a jit's replay reads the variable each call binds, and a variable bound inside the function keeps its value | `Jit › jit_lower › variables › a run binds each variable of the capture, and any other keeps its binding` |
| tinygrad: runtime/test_custom_kernel.py::TestCustomKernelArgs::test_captured_scalar_grad | the gradient of a kernel that closes over a variable | dropped: differentiation is excluded (README); the kernel's value: `EN › link and run › custom kernels with variables › a custom kernel that closes over a bound variable reads its value` |
| tinygrad: null/test_hcq2.py::TestHCQ2Schedule::test_a_copy_waits_for_the_kernel_when_the_scalar_is_first | a copy after a kernel whose first argument is a scalar waits for that kernel | dropped: command queues are not ported (D146); rig orders work by the memory it reads and writes, the scalar holding none |
| tinygrad: null/test_custom_kernel.py, runtime/test_custom_kernel.py | custom kernels scheduled and run | `custom_kernel.golden` and its compiled schedule; the kernels' codegen and values are Codegen's, Rangeify's and Cstyle's sections; the realized values are the `Tensor` surface |
| tinygrad: runtime/test_call.py (TestCall, TestCallSchedule, TestArgOrder, TestCallMultiSharded) | precompiled calls realized | `precompiled_scalar.golden`; scheduling is Schedule's section, the values the `Tensor` surface |
| tinygrad: runtime/test_after.py (12 tests) | ordering of assigns and their gradients | dropped here: Schedule's ordering (its section) and gradients (L8) |
| tinygrad: runtime/test_wait_loop.py::TestWaitLoop (7 tests) | loops without bounds, rendered and run | dropped here: Codegen's and Cstyle's (`Ops.loop`, `backedge`) |
| tinygrad: runtime/test_wait_loop.py::TestVolatileLoops::test_async_wait_ext | a kernel spinning on a word another thread writes | dropped: the device runtime's; tolk encodes no queue (D146) |

## Engine

The suite is `Tolk_engine` (`engine/tolk_engine/`), written `EN`
below. `EN › link and run › each recorded program writes what its tensors
compute` runs the Schedule suite's recorded
programs end to end: each is scheduled, compiled for the devices it names
(the host and software devices, `Run.devices`), linked with its storage bound
to buffers of small integers, and run, and its storage then holds what its
tensors compute (Tensors), with each variable at the value it runs with. `EN › link
and run › a schedule runs on the buffers each run binds to its parameters`
makes a program's buffers parameters of the compiled schedule and runs it on
two sets of buffers. `EN › GPUs` runs recorded programs, loops, a gather and
the `DEBUG` reports on Metal, CUDA, NV and AMD through rig, each skipping
without its GPU. `EN › timing` times a program on the host, on a software
device and on Metal.

### tinygrad

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `codegen/hcq2.py` `stage_copy` (no test) | a copy the device cannot do directly goes through a staging buffer on the host | dropped: staging is rig's (`Rig.Buffer.copy`, D146) |
| tinygrad: null/test_hcq2.py::TestHCQ2Link::test_eager_templates_compile_once | compiling a schedule again returns the compiled one | dropped here: the engine keeps no cache of links, and rune keeps its programs by key |
| tinygrad: null/test_hcq2.py::TestHCQ2Link::test_eager_templates_are_exportable | a compiled command template holds no runtime state | dropped: command queues are not ported (D146) |
| tinygrad: runtime/test_hcq2.py::TestHCQ2Schedule::test_repeated_copy | a copy out, a copy in and a copy out run in order | `EN › link and run › copies run in the order of their schedule` |
| tinygrad: runtime/test_hcq2.py::TestHCQ2Schedule::test_caches_hold_no_buffers | freeing the values frees the device memory | `EN › runs › a linked schedule holds its storage while it is reachable` |
| tinygrad: runtime/test_hcq2.py::TestHCQ2Schedule::test_jit_new_inputs_each_call, test_jit_symbolic | a captured jit's new inputs and bindings | the engine's half: `EN › link and run › a schedule runs on the buffers each run binds to its parameters`, `a schedule runs with each binding of its variables`; the jit is L8's |
| tinygrad: runtime/test_hcq2.py::TestHCQ2Schedule::test_jit_chained_kernels | each captured kernel reads what the one before wrote | `J › jit_lower`'s case `chain_of_three`; the synchronisation of a device's compute units is dropped, being rig's (D146) |
| tinygrad: runtime/test_hcq2.py::TestHCQ2Schedule::test_map_cpu_buffer_preserves_contents | mapping host memory for a device keeps its bytes | dropped: mapping is rig's (`Rig.Buffer.borrow`) |
| tinygrad: runtime/test_wait_loop.py::TestWaitLoop::test_wait_loop, test_nested_loop_in_range, test_two_sequential_loops | do-while loops count to 10, 12, 25 and 12 | `EN › kernels on the host › loops ›` "wait_loop runs its loops to 10", "nested_loop …", "two_loops …", "loop_in_loop …", from the Linearizer's goldens |
| tinygrad: runtime/test_wait_loop.py::TestWaitLoop::test_wait_loop_spec | the loop under `SPEC=2` | dropped: the specification is Spec's; the loop runs in `EN › kernels on the host › loops` |
| tinygrad: runtime/test_wait_loop.py::TestVolatileLoops::test_async_wait_ext | a kernel spins on a host word another thread sets | dropped: a run's waits are rig's (D146), so no program the engine runs spins on the host |
| tinygrad: runtime/test_profiler.py::TestProfiler::test_profile_kernel_run, test_profile_kernel_run_wait | a kernel run is one profile range named after the kernel | `EN › runs › each kernel of a run is in a span of the host under a profile`; on a GPU, `EN › GPUs › Metal › at DEBUG=2, a run prints a line per kernel` |
| tinygrad: runtime/test_profiler.py::TestProfiler::test_profile_copyin, test_profile_multiops, test_profile_multidev, runtime/test_profiler.py::TestSimpleProfiler::test_profiler, runtime/test_profiler.py::TestProfiler::test_cpu_profile | copies and host ranges are profile events | dropped: rig records its copies and host spans (`Nx_device.Profile`) |
| tinygrad: runtime/test_profiler.py::TestProfiler::test_profile_multidev_transfer, test_profile_graph | device-to-device transfers and graph events | dropped: hardware with two devices, and rig's calibration |
| tinygrad: runtime/test_search.py::TestSearch::test_beam_symbolic_kernel | beam search applies optimisations to a symbolic kernel | dropped here: the search is `Codegen.Opt.Search`'s; the timing it takes is `EN › timing` |
| tinygrad: runtime/test_after.py (12 tests) | ordered and disjoint stores, and the gradients through `after` | dropped: the `Tensor` surface and autodiff (rune, L9); the order of stores is Schedule's |

### Deferred to the engine by other sections

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: runtime/test_rangeify.py::TestDoubleMatmul::test_double_matmul, in Indexing's section | the numbers of two matmuls | `EN › link and run › each recorded program writes what its tensors compute › double_matmul` (slow) |
| tinygrad: null/test_call.py::TestCallCodegen::test_compiled_scalar_slots_are_not_call_slots, in Cstyle's section | a compiled program's variables are not its call's slots | `EN › link and run › each recorded program writes what its tensors compute › precompiled_scalar` |
| tinygrad: runtime/test_linearizer.py::TestLinearizer::test_arg_dedup, test_load_removed, test_assign_fold, in Codegen's section | realized values | `EN › link and run › each recorded program writes what its tensors compute` (assign, setitem, read_then_overwrite) |

## Jit

`J` is the `Jit` suite (`test/engine/jit`), `JB` its JITBEAM suite
(`test_jitbeam`), which runs once per setting of `JITBEAM`, since the
environment is read once per process. `J`'s goldens are 66 captures,
generated by `gen/engine/jit.py`: each function that tinygrad's four jit test
files compile, captured by `TinyJit` on its second call over realized buffers,
on the host and on CPU:1 to CPU:3. A case's goldens are its captured schedule, the buffers the capture
holds, its inputs in slot order, and what `jit_lower` makes of them; each case
records its variables with their bound values (`captures.golden`).

For each case, `J › jit_lower › lowers each recorded capture as its golden
states` compares the lowering with
tinygrad's, and checks that each input the schedule reaches is the parameter
of its slot, of its type, device and size, and that no other parameter is
bound; that the storage the lowering reaches is
the held storage of the capture that is no input, plus arenas the capture does
not reach; and that lowering twice gives the same schedule (`J › jit_lower › makes each input of a
recorded capture …`, `› places no held buffer …`, `› lowers a recorded capture the same
twice`). `J › jit_lower › a lowering of a recorded capture replays …` links the
lowering on the host and software devices and replays it as a jitted function
is called: one to three runs, the first from contents drawn from a seed for
each held buffer and input, each later one keeping what the runs before it
left, with new inputs; each variable takes the values tinygrad's tests replay
it with. After the last run, the held buffers and inputs hold what the captured
schedule leaves when it runs the same runs unplanned, compiled as it is with
its held buffers and inputs bound. `J › jit_lower › … a drawn capture …` states the same
laws over drawn captures: calls of compiled kernels and copies over buffers of
four or seventy floats on the host and CPU:1, whose inputs and constants no
call writes, holding the last buffer written and those the draw keeps. Every
case runs by default.

The parts of `engine/jit.py` that are not ported:

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `engine/jit.py` `prune_linear` | with `prune=True`, a capture runs once the calls that none of its inputs feeds, and replays the rest | dropped: rune never runs a capture's kernels once; the values they compute are captures, which the compiled function holds (RFC 0012) |
| tinygrad: `engine/jit.py` `CapturedJit.__call__`'s staging | a replay first copies each input that is a buffer of the captured schedule into fresh storage, through one linked schedule per set of such inputs | dropped: rune copies consumed storage that cannot lend before the run, and a program writes no other input (RFC 0012, Replaying) |
| tinygrad: `engine/jit.py` `JitError` | the jit's exception | dropped: its raisers are `CapturedJit.__call__`, for a written disk input, and the `Tensor` surface (arguments that differ from the capture's, nothing captured, a result that is no `Tensor`); rune's compiled call raises its own `Jit_error` (RFC 0012) |
| tinygrad: `engine/jit.py` `CapturedJit._linear`, `CapturedJit._linked` | a captured schedule is linked once per set of inputs it aliases, outside the link cache | `Tolk_engine.link`: the engine keeps no link cache; `J › jit_lower › a lowering of a recorded capture replays …` links each lowering once and replays it |
| tinygrad: `engine/jit.py` `CapturedJit.__call__` | a replay runs the linked schedule on the call's inputs and variables, and at `DEBUG=1` says how many calls it runs | `Tolk_engine.run`; `J › jit_lower › a lowering of a recorded capture replays …` (one per case); `EN › runs › at DEBUG=1, a run of ten calls says how many it runs`, `… of nine calls says nothing` |
| tinygrad: `engine/jit.py` `CapturedJit._symbolic_ret` | results of symbolic shape are rebound to the call's variables | dropped: `Tensor` surface; rune wraps each result (RFC 0012) |
| tinygrad: `engine/jit.py` `CapturedJit.free_intermediates` | the linked schedules, and the buffers they plan, are freed on demand | dropped: a linked schedule holds its arenas while it is reachable (`EN › runs › a linked schedule holds its storage while it is reachable`) |
| tinygrad: `engine/jit.py` `CapturedJit.__reduce__`, `_TinyJit.__reduce__` | a captured jit pickles | dropped: no persistent cache (RFC 0012) |
| tinygrad: `engine/jit.py` `_prepare_jit_inputs`, `_TinyJit`, `TinyJit` | the warm-up count, capture, argument checks and `Tensor` rebinding | dropped: `Tensor` surface; rune's compiled call traces directly and checks its keys (RFC 0012). The generator drives `TinyJit`'s capture to record the goldens |

### tinygrad

A case name `c` stands for its row `c` in each of the five groups of
recorded captures of `J › jit_lower`.

| Source | Behaviour | Outcome |
|---|---|---|
| tinygrad: `engine/jit.py` `jit_lower` | inputs become parameters of their slots, held buffers stay out of the plan, the schedule compiles with `JITBEAM`'s width | every case; `J › jit_lower` over drawn captures (four laws); `JB`, `Jit.width` among them |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_input_view | an input read through a view | `input_view` |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_planned_view_read | views of planned storage, one bitcast, are read by a later kernel | `planned_view_read` |
| tinygrad: runtime/test_setitem.py::TestSetitem::test_jit_setitem_after_assign | an element stored through a view of storage just written | `setitem_after_assign` |
| tinygrad: runtime/test_jit.py::TestJit::test_global_counters_jit | three chained kernels, and the counters a replay adds to | `chain_of_three`; the counters dropped: `GlobalCounters` is not ported, a run's work is its `DEBUG=2` lines (`EN`) |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_assign, test_jit_assign_int8; runtime/test_jit_footguns.py::TestJitCorrectBehavior::test_input_mutation_consistent | a kernel adds one to its input on every call | `assign`, `assign_int8` (each replay's later runs accumulate) |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_copyin | a constant of Python's data copied in on every call | `copyin` |
| tinygrad: runtime/test_jit.py::TestJit::test_jitted_clone | a clone | `clone` |
| tinygrad: runtime/test_jit.py::TestJit::test_jitted_transfers | two inputs copied to another device | `transfers` |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_several_devs | copies to a device, then kernels there | `several_devs` |
| tinygrad: runtime/test_jit.py::TestJit::test_jitted_view | a reduction bitcast and copied to another device | `view_bitcast` |
| tinygrad: runtime/test_jit.py::TestJit::test_jitbeam_triggers_beam | `JITBEAM` makes the lowering search kernels | `JB › JITBEAM=3 › a kernel is searched with JITBEAM's width, not BEAM's`, `… with BEAM at 0`, `… BEAM keeps its value once the lowering returns`; `JB › JITBEAM=0 › no kernel is searched whatever BEAM is`; `JB › JITBEAM unset › a kernel is searched with BEAM's width`, `… BEAM at 0 searches no kernel` |
| tinygrad: runtime/test_jit.py::TestJit::test_simple_jit_reset, test_simple_jit_norealize_list, test_simple_jit_norealize_dict, test_kwargs_jit, test_array_jit, test_method_jit | calling conventions of `TinyJit` and `reset` | dropped: `Tensor` surface (`_TinyJit`'s counter and rebinding); their capture is `add` |
| tinygrad: null/test_jit.py::TestJit::test_nothing_jitted, runtime/test_jit.py::TestJit::test_jit_zero_does_not_jit, test_jit_not_capturing, null/test_jit.py::TestJit::test_jit_shape_views_mismatch, test_jit_shape_views_mismatch_alt, test_jit_duplicate_fail, test_jit_output_non_tensor_fail, runtime/test_jit.py::TestJit::test_jit_init_empty, test_jit_const_input, test_jit_deviceless_compute_input; runtime/test_symbolic_jit.py::TestSymbolicJit::test_jit_symbolic_shape_mismatch | `JitError` for arguments, results and captures the `Tensor` surface refuses, `JIT=0`, `CAPTURING=0` | dropped: `Tensor` surface; rune's compiled call checks its keys and raises `Jit_error` (RFC 0012) |
| tinygrad: null/test_jit.py::TestJit::test_jit_schedules_in_realize_context | a capture is scheduled under the settings of its `realize` | dropped: `Tensor` surface; the settings in a schedule's key are Schedule's section |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_size1_input | an input of one element | `assign`, `explicit`, `two_kernels` |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_v_nojit_random_regen, test_jit_random_after_unrealized_random; runtime/test_jit.py::TestJitRandom::test_jit_rangeify | random tensors regenerate on each call, reproducibly from the seed | dropped: `Tensor`'s random state; nx's generator and its keys are rune's (RFC 0012) |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_realization_and_sampling | a weight the function closes over | `weight` |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_output_clone | a result cloned out of the jit's storage | dropped: `Tensor` surface; the capture is `explicit` |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_init_empty_alt | an input assigned from another | `assign_input` |
| tinygrad: runtime/test_jit.py::TestJit::test_jit_lazy_grad_after_replay | gradients created during capture are held, not planned | `lazy_grad` (`… places no held buffer or input in an arena`) |
| tinygrad: runtime/test_jit.py::TestCopyInsideJit::test_copy_inside_jit | a copy into the jit's device | `copy_inside` |
| tinygrad: runtime/test_jit.py::TestJitPrune::test_prune_w_copy_correct, test_prune_w_independent_copy_correct, test_simple_prune | pruned and unpruned captures of a function of a weight | the unpruned captures: `weights_copy`, `weights_independent_copy`, `weights_kernel`; pruning dropped (`prune_linear`, above) |
| tinygrad: runtime/test_jit.py::TestJitPrune::test_prune_w_reused_scratch, test_prune_input_view, test_prune_variable, test_prune_mstack_input | what a pruned capture keeps and shares | dropped: pruning (`prune_linear`, above) |
| tinygrad: runtime/test_jit.py::TestJitFree::test_free_intermediates | freeing intermediates keeps the buffers the function updates | `held_constant`; freeing dropped (`free_intermediates`, above) |
| tinygrad: runtime/test_jit.py::TestJitFree::test_updated_not_freed | a held buffer the function updates stays | `accumulator` (each replay's later runs accumulate) |
| tinygrad: runtime/test_jit.py::TestJitGraphSplit::test_jit_split_simple, test_jit_cpu_simple, test_jit_multidev, test_jit_multidev_xfer | kernels and copies across the host and devices with queues | `split_simple`, `split_cpu`, `split_cpu_several`, `split_multidev`, `split_multidev_xfer`, `split_multidev_copy` |
| tinygrad: runtime/test_jit.py::TestJitInsideJit::test_jit_jit_error | a jit inside a jit | dropped: `Tensor` surface; rune's nested calls are `Op.intercepted` (RFC 0010) |
| tinygrad: runtime/test_jit.py::TestJitCases::test_explicit, test_implicit_io | explicit and implicit inputs and outputs | `explicit`, `implicit_input`, `implicit_output`, `implicit_io` |
| tinygrad: runtime/test_jit_footguns.py::TestJitFootguns::test_output_buffer_reuse | a replay rewrites its output's storage | `sum` (the output is held; each replay's later runs rewrite it) |
| tinygrad: runtime/test_jit_footguns.py::TestJitFootguns::test_output_buffer_workaround | a result cloned out | dropped: `Tensor` surface |
| tinygrad: runtime/test_jit_footguns.py::TestJitFootguns::test_input_output_aliasing | two kernels, whose output is fed back as the next input | `two_kernels`; feeding a result back is rune's per-call copy (RFC 0012) |
| tinygrad: runtime/test_jit_footguns.py::TestJitFootguns::test_multiple_outputs_same_intermediate | two outputs of one window | `cat_window` |
| tinygrad: runtime/test_jit_footguns.py::TestJitFootguns::test_intra_kernel_output_input_aliasing | a window shifted into its own storage | `shift_window` (unpruned, 16 elements); the copy of the aliased input dropped (`_copy_input`, above) |
| tinygrad: runtime/test_jit_footguns.py::TestJitFootguns::test_slice_assign_works_without_realize | a held cache written at a variable position | `slice_assign` (`pos` over 0 to 3) |
| tinygrad: runtime/test_jit_footguns.py::TestJitFootguns::test_implicit_inputs_need_realize | a closed-over input | `implicit_input` |
| tinygrad: runtime/test_jit_footguns.py::TestJitFootguns::test_python_constants_frozen, test_unrealized_const_input_error, test_conditional_branches_frozen, test_positional_kwargs_cannot_mix, test_class_method_shared_across_instances, test_side_effects_only_during_capture, test_item_creates_unrealized_return, test_item_bakes_in_values, test_tolist_bakes_in_values; runtime/test_jit_footguns.py::TestJitCorrectBehavior::test_kwargs_order_doesnt_matter | tracing and argument semantics of `TinyJit` | dropped: `Tensor` surface; rune's compiled call traces and keys its calls (RFC 0012) |
| tinygrad: runtime/test_jit_footguns.py::TestJitFootguns::test_masked_select_static_size_jittable | data-dependent selections of static size | `masked_select`, `nonzero` |
| tinygrad: runtime/test_symbolic_jit.py::TestSymbolicJit (22 tests but `test_jit_symbolic_shape_mismatch`) | captures over symbolic views, replayed over the variables' values | `plus1`, `inner_bound_var_view`, `plus1_pad_view`, `plus1_pad`, `symbolic_add`, `symbolic_matmul`, `mixed_with_no_symbol_kernel`, `symbolic_attention`, `cat_dim0`, `cat_dim1`, `cat_dim0_two_vars`, `cat_dim1_two_vars`, `two_vars_plus1_ij`, `two_vars_plus1_ji`, `symbolic_shrink`, `symbolic_slice`, `slice_var_shape`, `ones_sum`, `mean` (`mean`, `mean0`, `mean1`), `mean_2d` (three), `var` (three), `var_2d` (three); `i` over 1 to 4, `j` over 2 to 4 |

### Measures

A run of `J` takes 5.8 s cold on fudge, `JB` 0.5 s. Coverage of `jit.ml` is 100% (12 of 12 points) from the
default run. ppx_windtrap finds no mutation site in `jit.ml`, so its
mutants were made by hand, each built and run against `J` and `JB`: the
inputs left as buffers (killed by the compiler: `param` unused), the slots
shifted by one, the inputs in reverse order, the held buffers ignored, no
plan, a parameter of one element, a parameter without a device, `JITBEAM`
ignored, and `JITBEAM` defaulting to 0 are killed. Two survive, equivalent:
`~pass:Fixed_point` in the substitution of the inputs, whose parameters hold no
input to rewrite again, and planning with the inputs held, which the
substitution has already replaced.

