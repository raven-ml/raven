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
21 Ops.SINK dtypes.void [19] KernelInfo(estimates=Estimates(ops=32, lds=64, mem=64), optimized=True)
22 Ops.LINEAR dtypes.void [0, 1, 2, 4, 5, 7, 8, 9, 10, 3, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21]
23 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(1) test(int* data0_16) {\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    int alu0 = ((Lidx0<8)?1:0);\n    for (int Lidx1 = 0; Lidx1 < alu0; Lidx1++) {\n      *(data0_16+Lidx0) = Lidx0;\n    }\n  }\n}"
24 Ops.PROGRAM dtypes.void [21, 22, 23] ProgramInfo(params=(%1,), globals=(0,), outs=(0,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
25 Ops.SINK dtypes.void [20, 24]

