# tolk D738 golden=753fa7da45aeb3f30341cb7427ec5259
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 8
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.AFTER dtypes.i32 [15, 3]
17 Ops.RANGE dtypes.i32 [16] (AxisType.WEAK, 2)
18 Ops.AFTER dtypes.f32 [6, 13, 17]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.CONST dtypes.weakint [] 32
22 Ops.PARAM dtypes.f32 [21] ParamArg(slot=0, dtype=dtypes.f32)
23 Ops.CONST dtypes.weakint [] 3
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [3, 24]
26 Ops.ADD dtypes.i32 [25, 17]
27 Ops.INDEX dtypes.f32 [22, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [20, 28]
30 Ops.STORE dtypes.void [19, 29]
31 Ops.END dtypes.void [30, 17]
32 Ops.AFTER dtypes.f32 [6, 31]
33 Ops.INDEX dtypes.f32 [32, 9]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.STORE dtypes.void [4, 34]
36 Ops.END dtypes.void [35, 3]
37 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
38 Ops.AFTER dtypes.i32 [2, 36]
39 Ops.RANGE dtypes.i32 [38] (AxisType.LOOP, 1)
40 Ops.INDEX dtypes.f32 [37, 39]
41 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
42 Ops.AFTER dtypes.f32 [41, 39]
43 Ops.INDEX dtypes.f32 [42, 9]
44 Ops.STORE dtypes.void [43, 12]
45 Ops.AFTER dtypes.i32 [15, 39]
46 Ops.RANGE dtypes.i32 [45] (AxisType.WEAK, 2, -1)
47 Ops.AFTER dtypes.f32 [41, 44, 46]
48 Ops.INDEX dtypes.f32 [47, 9]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.PARAM dtypes.f32 [21] ParamArg(slot=1, dtype=dtypes.f32)
51 Ops.SHL dtypes.i32 [39, 24]
52 Ops.ADD dtypes.i32 [51, 46]
53 Ops.INDEX dtypes.f32 [50, 52]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.ADD dtypes.f32 [49, 54]
56 Ops.STORE dtypes.void [48, 55]
57 Ops.END dtypes.void [56, 46]
58 Ops.AFTER dtypes.f32 [41, 57]
59 Ops.INDEX dtypes.f32 [58, 9]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.STORE dtypes.void [40, 60]
62 Ops.END dtypes.void [61, 39]
63 Ops.SINK dtypes.void [36, 62] KernelInfo(name="r_4_4_8", optimized=True)
64 Ops.SINK dtypes.void [36, 62] KernelInfo(name="r_4_4_8", estimates=Estimates(ops=64, lds=288, mem=288), optimized=True)
65 Ops.LINEAR dtypes.void [21, 22, 50, 0, 1, 37, 5, 6, 41, 2, 8, 9, 11, 12, 14, 15, 23, 24, 3, 7, 10, 16, 25, 13, 17, 18, 19, 20, 26, 27, 28, 29, 30, 31, 32, 33, 34, 4, 35, 36, 38, 39, 42, 43, 45, 51, 44, 46, 47, 48, 49, 52, 53, 54, 55, 56, 57, 58, 59, 60, 40, 61, 62, 64]
66 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(1) r_4_4_8(float* data0_32, float* data1_32, float* data2_4, float* data3_4) {\n  float buf0[1];\n  float buf1[1];\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {\n      float val0 = (*(data0_32+((Lidx0<<3)+Lidx2)));\n      *(buf0+0) = ((*(buf0+0))+val0);\n    }\n    *(data2_4+Lidx0) = (*(buf0+0));\n  }\n  for (int Lidx1 = 0; Lidx1 < 4; Lidx1++) {\n    *(buf1+0) = 0.0f;\n    for (int Lidx2_m1 = 0; Lidx2_m1 < 8; Lidx2_m1++) {\n      float val1 = (*(data1_32+((Lidx1<<3)+Lidx2_m1)));\n      *(buf1+0) = ((*(buf1+0))+val1);\n    }\n    *(data3_4+Lidx1) = (*(buf1+0));\n  }\n}"
67 Ops.PROGRAM dtypes.void [64, 65, 66] ProgramInfo(params=(%22, %50, %1, %37), globals=(0, 1, 2, 3), outs=(2, 3), ins=(0, 1), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
68 Ops.SINK dtypes.void [63, 67]

