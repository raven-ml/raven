# tolk D89 D653 golden=36b52225fb9f06be9f03ce87bdf2e96a
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakfloat [] 0.0
6 Ops.CAST dtypes.f32 [5] dtypes.f32
7 Ops.STORE dtypes.void [4, 6]
8 Ops.SINK dtypes.void [7] KernelInfo(name="r_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)),), optimized=True)
9 Ops.SINK dtypes.void [7] KernelInfo(name="r_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)),), estimates=Estimates(lds=4, mem=4), optimized=True)
10 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 9]
11 Ops.SOURCE dtypes.void [] "\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) r_4(float* data0_1) {\n  *(data0_1+0) = 0.0f;\n}"
12 Ops.PROGRAM dtypes.void [9, 10, 11] ProgramInfo(params=(%1,), globals=(0,), outs=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
13 Ops.SINK dtypes.void [8, 12]

