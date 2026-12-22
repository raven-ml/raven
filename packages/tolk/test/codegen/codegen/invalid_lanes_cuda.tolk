# tolk D89 D653 golden=ee2b1dee4c1df5e588353be198aa3f05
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
11 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(1) r_4(float* data0_1) {\n  *(data0_1+0) = 0.0f;\n}"
12 Ops.PROGRAM dtypes.void [9, 10, 11] ProgramInfo(params=(%1,), globals=(0,), outs=(0,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
13 Ops.SINK dtypes.void [8, 12]

