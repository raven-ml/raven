# tolk D563 golden=f0b5d783ecbe689a324260cefd9c5ede
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.CMPLT dtypes.bool [3, 5]
7 Ops.CONST dtypes.weakint [] 1
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.CONST dtypes.weakint [] 0
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.WHERE dtypes.i32 [6, 8, 10]
12 Ops.AFTER dtypes.i32 [11, 3]
13 Ops.AFTER dtypes.i32 [12, 3]
14 Ops.RANGE dtypes.i32 [13] (AxisType.LOOP, 1)
15 Ops.AFTER dtypes.i32 [1, 14]
16 Ops.INDEX dtypes.i32 [15, 3]
17 Ops.STORE dtypes.void [16, 3]
18 Ops.END dtypes.void [17, 14]
19 Ops.END dtypes.void [18, 3]
20 Ops.SINK dtypes.void [19] KernelInfo(optimized=True)
21 Ops.IF dtypes.void [6]
22 Ops.ENDIF dtypes.void [21]
23 Ops.END dtypes.void [22, 3]
24 Ops.SINK dtypes.void [23] KernelInfo(estimates=Estimates(ops=16, lds=64, mem=64), optimized=True)
25 Ops.AFTER dtypes.i32 [10, 21]
26 Ops.AFTER dtypes.i32 [1, 25]
27 Ops.INDEX dtypes.i32 [26, 3]
28 Ops.STORE dtypes.void [27, 3]
29 Ops.LINEAR dtypes.void [0, 1, 2, 4, 5, 9, 10, 3, 6, 9, 10, 21, 25, 26, 27, 28, 22, 23, 24]
30 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(1) test(int* data0_16) {\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    if ((Lidx0<8)) {\n      *(data0_16+Lidx0) = Lidx0;\n    }\n  }\n}"
31 Ops.PROGRAM dtypes.void [24, 29, 30] ProgramInfo(params=(%1,), globals=(0,), outs=(0,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
32 Ops.SINK dtypes.void [20, 31]

