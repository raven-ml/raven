# tolk D501 D563 golden=2d80e2f3e4a28d5b31f05fcdd05c2ddb
0 Ops.CONST dtypes.weakint [] 255
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 5
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 32
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "lidx0"
11 Ops.ADD dtypes.i32 [7, 10]
12 Ops.CAST dtypes.i32 [0] dtypes.i32
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.weakint [] 1
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.WHERE dtypes.i32 [13, 15, 17]
19 Ops.AFTER dtypes.i32 [18, 4, 10]
20 Ops.RANGE dtypes.i32 [19] (AxisType.LOOP, 1)
21 Ops.AFTER dtypes.i32 [1, 20]
22 Ops.INDEX dtypes.i32 [21, 11]
23 Ops.STORE dtypes.void [22, 11]
24 Ops.END dtypes.void [23, 20]
25 Ops.SINK dtypes.void [24] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
26 Ops.IF dtypes.void [13]
27 Ops.ENDIF dtypes.void [26]
28 Ops.SINK dtypes.void [27] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=256, lds=1024, mem=1020), optimized=True)
29 Ops.AFTER dtypes.i32 [17, 26]
30 Ops.AFTER dtypes.i32 [1, 29]
31 Ops.INDEX dtypes.i32 [30, 11]
32 Ops.STORE dtypes.void [31, 11]
33 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 16, 17, 26, 29, 30, 31, 32, 27, 28]
34 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(32) E_8_32(int* data0_255) {\n  int gidx0 = blockIdx.x; /* 8 */\n  int lidx0 = threadIdx.x; /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  if ((alu0<255)) {\n    *(data0_255+alu0) = alu0;\n  }\n}"
35 Ops.PROGRAM dtypes.void [28, 33, 34] ProgramInfo(global_size=(8, 1, 1), local_size=(32, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
36 Ops.SINK dtypes.void [25, 35]

