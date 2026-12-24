# tolk D29 D101 D220 D270 D488 D746 golden=cfec0d528ea53b28166bd1644f209ca0
case	kernel	renderer	opts	context	outcome	refused
swap_invalid_arg_0	add_one	metal	(Opt(op=OptOps.SWAP, axis=0, arg=99),)		KernelOptError	0
swap_invalid_arg_1	add_one	metal	(Opt(op=OptOps.SWAP, axis=0, arg=-1),)		KernelOptError	0
local_and_grouped_reduce_0	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)),)		ok	
local_and_grouped_reduce_1	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),)		ok	
local_and_grouped_reduce_2	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL, True)),)		ok	
local_and_grouped_reduce_3	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=1, arg=(64, AxisType.LOCAL, True)),)		ok	
local_and_grouped_reduce_4	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL, True)))		ok	
local_and_grouped_reduce_5	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL, True)))		ok	
local_and_grouped_reduce_6	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(64, AxisType.LOCAL, True)))		ok	
local_and_grouped_reduce_7	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST)))		ok	
local_and_grouped_reduce_8	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.LOCAL)))		ok	
local_and_grouped_reduce_9	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)))		ok	
local_and_grouped_reduce_10	local_and_grouped_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=6, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=8, arg=(2, AxisType.LOCAL)))		ok	
sum_and_max_grouped	sum_and_max	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(11, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.LOCAL, True)), Opt(op=OptOps.PADTO, axis=1, arg=32))		ok	
flip_pad_sum_grouped	flip_pad_sum	metal	(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.LOCAL, True)), Opt(op=OptOps.PADTO, axis=0, arg=8), Opt(op=OptOps.SPLIT, axis=0, arg=(12, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.LOCAL)))		ok	
strided_conv_grouped	strided_conv	metal	(Opt(op=OptOps.SPLIT, axis=5, arg=(0, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.LOCAL)))		ok	
cumsum_unrolled_padded	cumsum	cpu	(Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=4))		ok	
elementwise_upcast_2	elementwise	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)),)		ok	
elementwise_upcast_4	elementwise	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),)		ok	
elementwise_upcast_8	elementwise	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)),)		ok	
elementwise_full_upcast	elementwise_4	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),)		ok	
matmul_0	matmul	metal	(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)),)		ok	
matmul_1	matmul	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)))		ok	
matmul_2	matmul	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)))		ok	
matmul_3	matmul	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(32, AxisType.LOCAL, True)),)		ok	
matmul_4	matmul	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(32, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST)))		ok	
matmul_5	matmul	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(32, AxisType.LOCAL, True)))		ok	
matmul_6	matmul	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL, True)))		ok	
matmul_7	matmul	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(8, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.UPCAST)))		ok	
matmul_8	matmul	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(8, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)))		ok	
matmul_upcast_group	matmul	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(32, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST)))		ok	
double_reduce_0	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL, True)),)		ok	
double_reduce_1	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(32, AxisType.LOCAL, True)),)		ok	
double_reduce_2	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=3, arg=(2, AxisType.LOCAL, True)),)		ok	
double_reduce_3	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=3, arg=(32, AxisType.LOCAL, True)),)		ok	
double_reduce_4	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.LOCAL, True)))		ok	
double_reduce_5	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.LOCAL, True)))		ok	
double_reduce_6	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=4, arg=(64, AxisType.LOCAL, True)))		ok	
double_reduce_7	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST)))		ok	
double_reduce_8	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=4, arg=(32, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST)))		ok	
double_reduce_9	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=6, arg=(4, AxisType.LOCAL, True)))		ok	
double_reduce_10	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=6, arg=(32, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=5, arg=(4, AxisType.UPCAST)))		ok	
double_reduce_11	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(8, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=6, arg=(4, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)))		ok	
double_reduce_12	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(8, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=6, arg=(4, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=5, arg=(4, AxisType.UPCAST)))		ok	
double_reduce_13	double_reduce	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=6, arg=(4, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)))		ok	
padto_matmul_0	matmul_17x17	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_matmul_1	matmul_17x17	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_matmul_2	matmul_17x17	cpu	(Opt(op=OptOps.PADTO, axis=2, arg=32),)		ok	
padto_matmul_3	matmul_17x17	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.PADTO, axis=1, arg=32))		ok	
padto_matmul_4	matmul_17x17	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.PADTO, axis=1, arg=32), Opt(op=OptOps.PADTO, axis=2, arg=32))		ok	
padto_matmul_5	matmul_17x17	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.PADTO, axis=1, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.UPCAST)))		ok	
padto_upcasted_0	matmul_4x4	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)),)		ok	
padto_upcasted_1	matmul_4x4	cpu	(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)),)		ok	
padto_upcasted_2	matmul_4x4	cpu	(Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST)),)		ok	
padto_upcasted_3	matmul_4x4	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=8),)		ok	
padto_upcasted_4	matmul_4x4	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=8),)		ok	
padto_upcasted_5	matmul_4x4	cpu	(Opt(op=OptOps.PADTO, axis=2, arg=8),)		ok	
padto_upcasted_6	matmul_4x4	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=1, arg=8))		KernelOptError	1
padto_upcasted_7	matmul_4x4	cpu	(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=1, arg=8))		KernelOptError	1
padto_upcasted_8	matmul_4x4	cpu	(Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=2, arg=8))		KernelOptError	1
padto_shrunk_sum_0	shrunk_sum_0	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_sum_0_upcast	shrunk_sum_0	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)))		ok	
padto_shrunk_sum_1	shrunk_sum_1	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_sum_1_upcast	shrunk_sum_1	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)))		ok	
padto_shrunk_sum_axis_0	shrunk_sum	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_sum_0_axis_0	shrunk_sum_0	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_bool_sum_axis_0	shrunk_bool_sum	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_bool_sum_0_axis_0	shrunk_bool_sum_0	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_bool_any_axis_0	shrunk_bool_any	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_bool_any_0_axis_0	shrunk_bool_any_0	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_bool_any_1_axis_0	shrunk_bool_any_1	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_sum_axis_1	shrunk_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_shrunk_sum_0_axis_1	shrunk_sum_0	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_shrunk_bool_sum_axis_1	shrunk_bool_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_shrunk_bool_sum_0_axis_1	shrunk_bool_sum_0	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_shrunk_bool_any_axis_1	shrunk_bool_any	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_shrunk_bool_any_0_axis_1	shrunk_bool_any_0	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_shrunk_bool_any_1_axis_1	shrunk_bool_any_1	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_shrunk_sum_exp	shrunk_sum_exp	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_shrunk_sum_0_exp	shrunk_sum_0_exp	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_group_full_unroll_sum	group_full_unroll_sum	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(256, AxisType.LOCAL, True)), Opt(op=OptOps.PADTO, axis=3, arg=32), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(7, AxisType.UPCAST)))		ok	
padto_unrolled_sum_4	row_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)))		ok	
padto_unrolled_max_4	row_max	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)))		ok	
padto_unrolled_sum_0	row_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)))		ok	
padto_unrolled_max_0	row_max	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)))		ok	
padto_unrolled_upcast	row_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)))		ok	
padto_then_local	matmul_17x17	metal	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)))		ok	
padto_then_group	matmul_17x17	metal	(Opt(op=OptOps.PADTO, axis=2, arg=32), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)))		ok	
local_then_padto_group	row_sum	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=2, arg=32), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)))		ok	
padto_nested_max_then_sum	max_then_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=4),)		ok	
padto_nested_neg_sum_then_max	neg_sum_then_max	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=4),)		ok	
padto_nested_prod_then_sum	prod_then_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=4),)		ok	
padto_nested_both	max_then_sum	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.PADTO, axis=1, arg=4))		ok	
padto_unindexed_repeat	repeated_sum	cpu	(Opt(op=OptOps.PADTO, axis=2, arg=32),)		ok	
padto_unindexed_unrolled	repeated_row_sum	cpu	(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=1, arg=3))		ok	
padto_unindexed_cat	cat_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=4),)		ok	
padto_unindexed_prod	repeated_prod	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=3),)		ok	
padto_twice	row_sum_7	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=8), Opt(op=OptOps.PADTO, axis=1, arg=16))		ok	
padto_all	row_all	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=8),)		ok	
padto_masked_sum_8	masked_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=8),)		ok	
padto_masked_sum_32	masked_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_prefix_masked_sum	prefix_masked_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=8),)		ok	
padto_masked_prod	masked_prod	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=8),)		ok	
padto_unrolled_prod	row_prod	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)))		ok	
padto_arg_0	row_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=-4),)		KernelOptError	0
padto_arg_1	row_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=0),)		KernelOptError	0
padto_arg_2	row_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=1),)		KernelOptError	0
padto_exp_sum	exp_sum	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_exp_sum_0	exp_sum_0	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_compare_sum	compare_sum	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_compare_sum_0	compare_sum_0	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_max_0	max_0	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_max_0_upcast	max_0	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)))		ok	
padto_max_1	max_1	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_max_1_upcast	max_1	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)))		ok	
padto_max_all	max_all	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_max_0_axis_1	max_0	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=32),)		ok	
padto_where	where_max	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_where_upcast	where_max	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)))		ok	
padto_where_multioutput	where_max_multioutput	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32),)		ok	
padto_where_multioutput_upcast	where_max_multioutput	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)))		ok	
color_shapes_0	matmul_32x32	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)),)		ok	
color_shapes_1	matmul_32x32	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(2, AxisType.LOCAL)))		ok	
color_shapes_2	matmul_32x32	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST)))		ok	
color_shapes_3	matmul_32x32	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(2, AxisType.UPCAST)))		ok	
color_shapes_4	matmul_32x32	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST)))		ok	
arange_local	arange	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)),)		ok	
arange_local_upcast	arange	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)))		ok	
top_split_upcast	sum_rows_64	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST, True)),)		ok	
double_sum_group	double_sum	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL, True)),)		ok	
double_sum_unroll_group	double_sum	metal	(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL, True)))		KernelOptError	1
double_sum_group_twice	double_sum	metal	(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL, True)))		ok	
sibling_sums_group	sibling_sums	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL, True)),)		ok	
ten_sums_group	ten_sums	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(1024, AxisType.LOCAL, True)),)		KernelOptError	0
ten_shared_sums_group	ten_shared_sums	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(256, AxisType.LOCAL, True)),)		ok	
ten_shared_sums_group_unfit	ten_shared_sums	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(1024, AxisType.LOCAL, True)),)		KernelOptError	0
single_kernel_softmax_group	single_kernel_softmax	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)),)		ok	
split_axis_negative	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=-1, arg=(2, AxisType.UPCAST)),)		KernelOptError	0
split_axis_past_end	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.UPCAST)),)		KernelOptError	0
split_last_axis	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.UPCAST)),)		ok	
padto_axis_past_end	sum_rows	cpu	(Opt(op=OptOps.PADTO, axis=2, arg=64),)		KernelOptError	0
swap_axis_past_end	matmul	metal	(Opt(op=OptOps.SWAP, axis=3, arg=0),)		KernelOptError	0
split_amount_one	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(1, AxisType.UPCAST)),)		KernelOptError	0
split_amount_negative	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(-2, AxisType.UPCAST)),)		KernelOptError	0
local_without_locals	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)),)		KernelOptError	0
unroll_over_32	sum_rows_64	cpu	(Opt(op=OptOps.SPLIT, axis=1, arg=(64, AxisType.UPCAST)),)		KernelOptError	0
unroll_32	sum_rows_64	cpu	(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.UPCAST)),)		ok	
upcast_over_16	sum_rows_64	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.UPCAST)),)		KernelOptError	0
upcast_16	sum_rows_64	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),)		ok	
upcast_reduce	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.UPCAST)),)		ok	
unroll_global	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)),)		ok	
split_not_dividing	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)),)		KernelOptError	0
group_over_shared_memory	matmul	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(8, AxisType.LOCAL)))		KernelOptError	3
group_at_shared_memory	matmul	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL)))		ok	
local_after_group_over_shared_memory	matmul	metal	(Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL, True)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)))		KernelOptError	3
unroll_without_reduce	add_one	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)),)		ok	
padto_upcast_axis	sum_rows	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=1, arg=32))		KernelOptError	1
padto_quadruple	row_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=68),)		KernelOptError	0
padto_under_quadruple	row_sum	cpu	(Opt(op=OptOps.PADTO, axis=1, arg=64),)		ok	
padto_symbolic_axis	variable_add	cpu	(Opt(op=OptOps.PADTO, axis=0, arg=4),)		KernelOptError	0
split_symbolic_axis	variable_add	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)),)		KernelOptError	0
padto_warp_axis	custom_warp_sum	metal	(Opt(op=OptOps.PADTO, axis=1, arg=16),)		KernelOptError	0
swap_globals	matmul	metal	(Opt(op=OptOps.SWAP, axis=0, arg=1),)		ok	
swap_not_global	matmul	metal	(Opt(op=OptOps.SWAP, axis=0, arg=2),)		KernelOptError	0
swap_then_split	matmul	metal	(Opt(op=OptOps.SWAP, axis=0, arg=1), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)))		ok	
swap_on_cpu	matmul_4x4	cpu	(Opt(op=OptOps.SWAP, axis=0, arg=1),)		KernelOptError	0
swap_with_itself	matmul	metal	(Opt(op=OptOps.SWAP, axis=0, arg=0),)		ok	
swap_with_past_end	matmul	metal	(Opt(op=OptOps.SWAP, axis=0, arg=3),)		KernelOptError	0
local_ignores_shared_memory	matmul	small_shared	(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)),)		ok	
tc_on_cpu	matmul	cpu	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		KernelOptError	0
tc_not_first	matmul	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)))		KernelOptError	1
tc_negative_axis	matmul	metal	(Opt(op=OptOps.TC, axis=-1, arg=(-1, 0, 1)),)		KernelOptError	0
tc_select_out_of_range	matmul	metal	(Opt(op=OptOps.TC, axis=0, arg=(5, 0, 1)),)		KernelOptError	0
tc_select_negative	matmul	metal	(Opt(op=OptOps.TC, axis=0, arg=(-2, 0, 1)),)		KernelOptError	0
tc_opt_out_of_range	matmul	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 3, 1)),)		KernelOptError	0
tc_use_tc_zero	matmul	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 0)),)		KernelOptError	0
tc_use_tc_out_of_range	matmul	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 3)),)		KernelOptError	0
tc_without_reduce	add_one	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		KernelOptError	0
tc_on_max	row_max	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		KernelOptError	0
tc_operands_swapped	matmul	metal	(Opt(op=OptOps.TC, axis=1, arg=(-1, 0, 1)),)		ok	
tc_axis_out_of_choices	matmul	metal	(Opt(op=OptOps.TC, axis=2, arg=(-1, 0, 1)),)		KernelOptError	0
custom_gemm_group	custom_gemm	amd	(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)),)		KernelOptError	0
custom_gemm_unroll	custom_gemm	cpu	(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST)),)		KernelOptError	0
stage_then_reduce_globals	stage_then_reduce	metal	()		ok	
stage_outside_an_output_globals	stage_outside_an_output	metal	()		ok	
loop_counter_upcast	loop_counter	cpu	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)),)		ok	
local_sum_axes	custom_local_sum	metal	()		ok	
warp_sum_axes	custom_warp_sum	metal	()		ok	
group_beyond_host_integers	huge_local	metal	(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL, True)),)		KernelOptError	0
group_within_symbolic_shared_memory	symbolic_local_8	small_shared	(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL, True)),)		ok	
group_maybe_beyond_symbolic_shared_memory	symbolic_local_16	small_shared	(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL, True)),)		ValueError	0
padto_beyond_host_integers	huge_global	metal	(Opt(op=OptOps.PADTO, axis=0, arg=4),)		ok	
local_whole_axis_beyond_host_integers	huge_global	metal	(Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.LOCAL)))		KernelOptError	1
upcasts_beyond_host_integers	huge_upcasts	metal	()		ok	
flatten_keeps_a_closed_extent	closed_extent	cpu	()		ok	
nested_end_globals	nested_end	metal	()		ok	
launched_upcast	launched	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)),)		ok	
split_int32_axis	int32_axis	metal	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)),)		ok	
padto_reduction_bound	bounded_reduction	amd	(Opt(op=OptOps.PADTO, axis=0, arg=8),)		ok	
upcast_both_roles	sum_rows_64	cpu	(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)))		ok	
group_beside_unrolled_reduce	sum_rows_64	tiny_shared	(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(32, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL)))		ok	
double_sum_unrolled_group	double_sum	metal	(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)))		KernelOptError	1
tc_metal_0_basic	tc_metal_0	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_metal_0_padded_0	tc_metal_0_padded	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_metal_0_padded_1	tc_metal_0_padded	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 1, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_metal_0_padded_2	tc_metal_0_padded	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	ok	
tc_metal_0_small_n	tc_metal_0_small_n	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_metal_0_small_m	tc_metal_0_small_m	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_metal_0_small_k	tc_metal_0_small_k	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_metal_1_basic	tc_metal_1	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_metal_2_basic	tc_metal_2	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_metal_3_basic	tc_metal_3	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_metal_4_basic	tc_metal_4	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_metal_tiled_extra_locals	tc_metal_tiled	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_metal_tiled_use_tc_2	tc_metal_tiled	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),)	ALLOW_TF32=1	ok	
tc_metal_tiled_use_tc_2_upcast	tc_metal_tiled	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_metal_tiled_opt_1_upcast	tc_metal_tiled	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 1, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_metal_tiled_opt_1_local	tc_metal_tiled	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 1, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_metal_batched_upcast	tc_metal_batched	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_metal_padto_warp	tc_metal_64	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.PADTO, axis=2, arg=7))	ALLOW_TF32=1	KernelOptError	1
tc_metal_group_2	tc_metal_group	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_metal_group_2_top	tc_metal_group	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.LOCAL, True)))	ALLOW_TF32=1	ok	
tc_metal_group_4	tc_metal_group	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_metal_group_4_top	tc_metal_group	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL, True)))	ALLOW_TF32=1	ok	
tc_metal_unroll	tc_metal_group	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=2, arg=(2, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_metal_failed_padto	tc_metal_failed_padto	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_metal_nested_reduce	tc_metal_nested_reduce	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_metal_contracted_m	tc_metal_contracted_m	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_metal_padto_unroll	tc_metal_ragged	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)), Opt(op=OptOps.PADTO, axis=4, arg=4), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(0, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_metal_padto_upcast	tc_metal_ragged	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_metal_padto_shifted_operand	tc_metal_shifted	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	ok	
tc_metal_padto_masked_operand	tc_metal_masked	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	ok	
tc_metal_shape_padded	tc_metal_17_23_29	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 2)),)	ALLOW_TF32=1	ok	
tc_metal_padto_full_upcast	tc_metal_17_23_29	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_metal_unroll_relu	tc_metal_relu	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_metal_half_128_0	tc_metal_half_128	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		ok	
tc_metal_half_128_1	tc_metal_half_128	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)))		ok	
tc_metal_half_128_2	tc_metal_half_128	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)))		ok	
tc_metal_half_128_3	tc_metal_half_128	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)))		ok	
tc_metal_half_128_4	tc_metal_half_128	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.UPCAST)))		ok	
tc_metal_half_128_5	tc_metal_half_128	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=5, arg=(2, AxisType.UPCAST)))		ok	
tc_metal_half_128_6	tc_metal_half_128	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=6, arg=(2, AxisType.UPCAST)))		ok	
tc_metal_half_128_7	tc_metal_half_128	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=6, arg=(4, AxisType.UPCAST)))		ok	
tc_cuda_0_basic	tc_cuda_0	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_cuda_0_padded_0	tc_cuda_0_padded	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_0_padded_1	tc_cuda_0_padded	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 1, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_0_padded_2	tc_cuda_0_padded	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	ok	
tc_cuda_0_small_n	tc_cuda_0_small_n	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_0_small_m	tc_cuda_0_small_m	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_0_small_k	tc_cuda_0_small_k	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_1_basic	tc_cuda_1	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_cuda_2_basic	tc_cuda_2	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_cuda_3_basic	tc_cuda_3	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_cuda_4_basic	tc_cuda_4	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_cuda_5_basic	tc_cuda_5	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_cuda_6_basic	tc_cuda_6	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_7_basic	tc_cuda_7	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_tiled_extra_locals	tc_cuda_tiled	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_cuda_tiled_use_tc_2	tc_cuda_tiled	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),)	ALLOW_TF32=1	ok	
tc_cuda_tiled_use_tc_2_upcast	tc_cuda_tiled	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_cuda_tiled_opt_1_upcast	tc_cuda_tiled	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 1, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_cuda_tiled_opt_1_local	tc_cuda_tiled	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 1, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_cuda_batched_upcast	tc_cuda_batched	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_cuda_padto_warp	tc_cuda_64	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.PADTO, axis=2, arg=7))	ALLOW_TF32=1	KernelOptError	1
tc_cuda_group_2	tc_cuda_group	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_cuda_group_2_top	tc_cuda_group	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.LOCAL, True)))	ALLOW_TF32=1	ok	
tc_cuda_group_4	tc_cuda_group	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_cuda_group_4_top	tc_cuda_group	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL, True)))	ALLOW_TF32=1	ok	
tc_cuda_unroll	tc_cuda_group	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=4, arg=(2, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_cuda_failed_padto	tc_cuda_failed_padto	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_nested_reduce	tc_cuda_nested_reduce	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_contracted_m	tc_cuda_contracted_m	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_cuda_padto_unroll	tc_cuda_ragged	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)), Opt(op=OptOps.PADTO, axis=6, arg=4), Opt(op=OptOps.SPLIT, axis=6, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=6, arg=(0, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_cuda_padto_upcast	tc_cuda_ragged	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_cuda_padto_shifted_operand	tc_cuda_shifted	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	ok	
tc_cuda_padto_masked_operand	tc_cuda_masked	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	ok	
tc_cuda_shape_padded	tc_cuda_17_23_29	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 2)),)	ALLOW_TF32=1	ok	
tc_cuda_padto_full_upcast	tc_cuda_17_23_29	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_cuda_unroll_relu	tc_cuda_relu	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=5, arg=(2, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_cuda_half_128_0	tc_cuda_half_128	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		ok	
tc_cuda_half_128_1	tc_cuda_half_128	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)))		ok	
tc_cuda_half_128_2	tc_cuda_half_128	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)))		ok	
tc_cuda_half_128_3	tc_cuda_half_128	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)))		ok	
tc_cuda_half_128_4	tc_cuda_half_128	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=6, arg=(2, AxisType.UPCAST)))		ok	
tc_cuda_half_128_5	tc_cuda_half_128	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=7, arg=(2, AxisType.UPCAST)))		ok	
tc_cuda_half_128_6	tc_cuda_half_128	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=8, arg=(2, AxisType.UPCAST)))		ok	
tc_cuda_half_128_7	tc_cuda_half_128	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=8, arg=(4, AxisType.UPCAST)))		ok	
tc_amd_0_basic	tc_amd_0	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_amd_0_padded_0	tc_amd_0_padded	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_amd_0_padded_1	tc_amd_0_padded	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 1, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_amd_0_padded_2	tc_amd_0_padded	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	ok	
tc_amd_0_small_n	tc_amd_0_small_n	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_amd_0_small_m	tc_amd_0_small_m	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_amd_0_small_k	tc_amd_0_small_k	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_amd_1_basic	tc_amd_1	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_amd_2_basic	tc_amd_2	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_amd_3_basic	tc_amd_3	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
tc_amd_tiled_extra_locals	tc_amd_tiled	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_amd_tiled_use_tc_2	tc_amd_tiled	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),)	ALLOW_TF32=1	ok	
tc_amd_tiled_use_tc_2_upcast	tc_amd_tiled	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_amd_tiled_opt_1_upcast	tc_amd_tiled	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 1, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_amd_tiled_opt_1_local	tc_amd_tiled	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 1, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_amd_batched_upcast	tc_amd_batched	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_amd_padto_warp	tc_amd_64	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.PADTO, axis=2, arg=7))	ALLOW_TF32=1	KernelOptError	1
tc_amd_group_2	tc_amd_group	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=5, arg=(2, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_amd_group_2_top	tc_amd_group	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=5, arg=(2, AxisType.LOCAL, True)))	ALLOW_TF32=1	ok	
tc_amd_group_4	tc_amd_group	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=5, arg=(4, AxisType.LOCAL)))	ALLOW_TF32=1	ok	
tc_amd_group_4_top	tc_amd_group	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=5, arg=(4, AxisType.LOCAL, True)))	ALLOW_TF32=1	ok	
tc_amd_unroll	tc_amd_group	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=5, arg=(2, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_amd_failed_padto	tc_amd_failed_padto	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_amd_nested_reduce	tc_amd_nested_reduce	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_amd_contracted_m	tc_amd_contracted_m	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	KernelOptError	0
tc_amd_padto_unroll	tc_amd_ragged	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)), Opt(op=OptOps.PADTO, axis=7, arg=4), Opt(op=OptOps.SPLIT, axis=7, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=7, arg=(0, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_amd_padto_upcast	tc_amd_ragged	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_amd_padto_shifted_operand	tc_amd_shifted	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	ok	
tc_amd_padto_masked_operand	tc_amd_masked	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)	ALLOW_TF32=1	ok	
tc_amd_shape_padded	tc_amd_17_23_29	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 2)),)	ALLOW_TF32=1	ok	
tc_amd_padto_full_upcast	tc_amd_17_23_29	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_amd_unroll_relu	tc_amd_relu	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=5, arg=(2, AxisType.UPCAST)))	ALLOW_TF32=1	ok	
tc_amd_half_128_0	tc_amd_half_128	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		ok	
tc_amd_half_128_1	tc_amd_half_128	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)))		ok	
tc_amd_half_128_2	tc_amd_half_128	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)))		ok	
tc_amd_half_128_3	tc_amd_half_128	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)))		ok	
tc_amd_half_128_4	tc_amd_half_128	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=7, arg=(2, AxisType.UPCAST)))		ok	
tc_amd_half_128_5	tc_amd_half_128	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=8, arg=(2, AxisType.UPCAST)))		ok	
tc_amd_half_128_6	tc_amd_half_128	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=9, arg=(2, AxisType.UPCAST)))		ok	
tc_amd_half_128_7	tc_amd_half_128	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=9, arg=(4, AxisType.UPCAST)))		ok	
tc_metal_conv_0	tc_metal_conv	metal	(Opt(op=OptOps.TC, axis=0, arg=(-1, 2, 1)),)		ok	
tc_metal_conv_1	tc_metal_conv	metal	(Opt(op=OptOps.TC, axis=1, arg=(-1, 2, 1)),)		ok	
tc_metal_conv_2	tc_metal_conv	metal	(Opt(op=OptOps.TC, axis=2, arg=(-1, 2, 1)),)		ok	
tc_metal_conv_3	tc_metal_conv	metal	(Opt(op=OptOps.TC, axis=3, arg=(-1, 2, 1)),)		ok	
tc_metal_conv_4	tc_metal_conv	metal	(Opt(op=OptOps.TC, axis=4, arg=(-1, 2, 1)),)		ok	
tc_metal_conv_5	tc_metal_conv	metal	(Opt(op=OptOps.TC, axis=5, arg=(-1, 2, 1)),)		ok	
tc_metal_conv_6	tc_metal_conv	metal	(Opt(op=OptOps.TC, axis=6, arg=(-1, 2, 1)),)		ok	
tc_metal_conv_7	tc_metal_conv	metal	(Opt(op=OptOps.TC, axis=7, arg=(-1, 2, 1)),)		ok	
tc_metal_conv_8	tc_metal_conv	metal	(Opt(op=OptOps.TC, axis=8, arg=(-1, 2, 1)),)		ok	
tc_cuda_widened_half	tc_widened_half	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		ok	
tc_cuda_widened_half_shaped	tc_widened_half_16	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),)		ok	
tc_cuda_widened_bfloat	tc_widened_bfloat	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		ok	
tc_cuda_widened_bfloat_shaped	tc_widened_bfloat_16	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),)		ok	
tc_amd_widened_half	tc_widened_half	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		ok	
tc_amd_widened_half_shaped	tc_widened_half_16	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),)		ok	
tc_amd_widened_bfloat	tc_widened_bfloat	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		ok	
tc_amd_widened_bfloat_shaped	tc_widened_bfloat_16	amd	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),)		ok	
tc_amd_loop_acc_tc	tc_amd_loop_acc	amd	(Opt(op=OptOps.TC, axis=0, arg=(0, 0, 1)),)		KernelOptError	0
tc_cuda_float_without_tf32	tc_cuda_5	cuda	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		KernelOptError	0
tc_nv_float_without_tf32	tc_cuda_5	nv	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)		KernelOptError	0
tc_nv_float	tc_cuda_5	nv	(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),)	ALLOW_TF32=1	ok	
