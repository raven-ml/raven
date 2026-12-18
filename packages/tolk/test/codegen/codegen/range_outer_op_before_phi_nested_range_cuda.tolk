# tolk D89 golden=a26ee5f31db813f0733913b2a4b151ae
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 2
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.AFTER dtypes.f32 [5, 9, 12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.PARAM dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 12]
18 Ops.LOAD dtypes.f32 [17]
19 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
20 Ops.INDEX dtypes.f32 [19, 3]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.ADD dtypes.f32 [18, 21]
23 Ops.ADD dtypes.f32 [15, 22]
24 Ops.STORE dtypes.void [14, 23]
25 Ops.END dtypes.void [24, 12]
26 Ops.AFTER dtypes.f32 [5, 25]
27 Ops.INDEX dtypes.f32 [26, 3]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CONST dtypes.weakfloat [] 3.0
30 Ops.CAST dtypes.f32 [29] dtypes.f32
31 Ops.MUL dtypes.f32 [28, 30]
32 Ops.ADD dtypes.f32 [31, 21]
33 Ops.STORE dtypes.void [4, 32]
34 Ops.SINK dtypes.void [33] KernelInfo(name="r_2", optimized=True)
35 Ops.SINK dtypes.void [33] KernelInfo(name="r_2", estimates=Estimates(ops=6, lds=16, mem=16), optimized=True)
36 Ops.LINEAR dtypes.void [0, 1, 10, 16, 19, 5, 2, 3, 20, 21, 6, 7, 8, 11, 9, 12, 13, 14, 15, 17, 18, 22, 23, 24, 25, 26, 27, 28, 4, 29, 30, 31, 32, 33, 35]
37 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(1) r_2(float* data0_1, float* data1_2, float* data2_1) {\n  float buf0[1];\n  float val0 = (*(data2_1+0));\n  *(buf0+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {\n    float val1 = (*(data1_2+Lidx0));\n    *(buf0+0) = ((*(buf0+0))+(val1+val0));\n  }\n  *(data0_1+0) = (((*(buf0+0))*3.0f)+val0);\n}"
38 Ops.PROGRAM dtypes.void [35, 36, 37] ProgramInfo(params=(%1, %16, %19), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
39 Ops.SINK dtypes.void [34, 38]

