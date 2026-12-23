# tolk D563 golden=e13bf49d19010664d63d5b404b64515a
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx0"
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.CMPNE dtypes.bool [3, 5]
7 Ops.CONST dtypes.weakint [] 1
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.WHERE dtypes.i32 [6, 8, 5]
10 Ops.RANGE dtypes.i32 [9] (AxisType.LOOP, 0)
11 Ops.AFTER dtypes.i32 [1, 10]
12 Ops.INDEX dtypes.i32 [11, 3]
13 Ops.STORE dtypes.void [12, 8]
14 Ops.END dtypes.void [13, 10]
15 Ops.SINK dtypes.void [14] KernelInfo(optimized=True)
16 Ops.SINK dtypes.void [14] KernelInfo(estimates=Estimates(ops=8, lds=16, mem=16), optimized=True)
17 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16]
18 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(4) test(int* data0_4) {\n  int lidx0 = threadIdx.x; /* 4 */\n  int alu0 = ((lidx0!=0)?1:0);\n  for (int Lidx0 = 0; Lidx0 < alu0; Lidx0++) {\n    *(data0_4+lidx0) = 1;\n  }\n}"
19 Ops.PROGRAM dtypes.void [16, 17, 18] ProgramInfo(local_size=(4, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
20 Ops.SINK dtypes.void [15, 19]

