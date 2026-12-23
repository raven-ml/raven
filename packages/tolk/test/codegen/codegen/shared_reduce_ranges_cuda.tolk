# tolk D738 golden=9850c224d9d56c12862d9ee58c221d63
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.AFTER dtypes.i32 [15, 3]
17 Ops.RANGE dtypes.i32 [16] (AxisType.WEAK, 3)
18 Ops.AFTER dtypes.f32 [6, 13, 17]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.CONST dtypes.weakint [] 64
22 Ops.PARAM dtypes.f32 [21] ParamArg(slot=0, dtype=dtypes.f32)
23 Ops.SHL dtypes.i32 [3, 2]
24 Ops.ADD dtypes.i32 [23, 17]
25 Ops.INDEX dtypes.f32 [22, 24]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.ADD dtypes.f32 [20, 26]
28 Ops.STORE dtypes.void [19, 27]
29 Ops.END dtypes.void [28, 17]
30 Ops.AFTER dtypes.f32 [6, 29]
31 Ops.INDEX dtypes.f32 [30, 9]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.STORE dtypes.void [4, 32]
34 Ops.END dtypes.void [33, 3]
35 Ops.PARAM dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32)
36 Ops.AFTER dtypes.i32 [2, 34]
37 Ops.RANGE dtypes.i32 [36] (AxisType.LOOP, 1)
38 Ops.INDEX dtypes.f32 [35, 37]
39 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
40 Ops.AFTER dtypes.f32 [39, 37]
41 Ops.INDEX dtypes.f32 [40, 9]
42 Ops.STORE dtypes.void [41, 12]
43 Ops.AFTER dtypes.i32 [15, 37]
44 Ops.RANGE dtypes.i32 [43] (AxisType.WEAK, 3, -1)
45 Ops.AFTER dtypes.f32 [39, 42, 44]
46 Ops.INDEX dtypes.f32 [45, 9]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.PARAM dtypes.f32 [21] ParamArg(slot=1, dtype=dtypes.f32)
49 Ops.SHL dtypes.i32 [37, 2]
50 Ops.ADD dtypes.i32 [49, 44]
51 Ops.INDEX dtypes.f32 [48, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.ADD dtypes.f32 [47, 52]
54 Ops.STORE dtypes.void [46, 53]
55 Ops.END dtypes.void [54, 44]
56 Ops.AFTER dtypes.f32 [39, 55]
57 Ops.INDEX dtypes.f32 [56, 9]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.STORE dtypes.void [38, 58]
60 Ops.END dtypes.void [59, 37]
61 Ops.PARAM dtypes.f32 [0] ParamArg(slot=5, dtype=dtypes.f32)
62 Ops.AFTER dtypes.i32 [2, 60]
63 Ops.RANGE dtypes.i32 [62] (AxisType.LOOP, 2)
64 Ops.INDEX dtypes.f32 [61, 63]
65 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
66 Ops.AFTER dtypes.f32 [65, 63]
67 Ops.INDEX dtypes.f32 [66, 9]
68 Ops.STORE dtypes.void [67, 12]
69 Ops.AFTER dtypes.i32 [15, 63]
70 Ops.RANGE dtypes.i32 [69] (AxisType.WEAK, 3, -2)
71 Ops.AFTER dtypes.f32 [65, 68, 70]
72 Ops.INDEX dtypes.f32 [71, 9]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.PARAM dtypes.f32 [21] ParamArg(slot=2, dtype=dtypes.f32)
75 Ops.SHL dtypes.i32 [63, 2]
76 Ops.ADD dtypes.i32 [75, 70]
77 Ops.INDEX dtypes.f32 [74, 76]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.ADD dtypes.f32 [73, 78]
80 Ops.STORE dtypes.void [72, 79]
81 Ops.END dtypes.void [80, 70]
82 Ops.AFTER dtypes.f32 [65, 81]
83 Ops.INDEX dtypes.f32 [82, 9]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.STORE dtypes.void [64, 84]
86 Ops.END dtypes.void [85, 63]
87 Ops.SINK dtypes.void [34, 60, 86] KernelInfo(name="r_4_4_4_16", optimized=True)
88 Ops.SINK dtypes.void [34, 60, 86] KernelInfo(name="r_4_4_4_16", estimates=Estimates(ops=192, lds=816, mem=816), optimized=True)
89 Ops.LINEAR dtypes.void [21, 22, 48, 74, 0, 1, 35, 61, 5, 6, 39, 65, 2, 8, 9, 11, 12, 14, 15, 3, 7, 10, 16, 23, 13, 17, 18, 19, 20, 24, 25, 26, 27, 28, 29, 30, 31, 32, 4, 33, 34, 36, 37, 40, 41, 43, 49, 42, 44, 45, 46, 47, 50, 51, 52, 53, 54, 55, 56, 57, 58, 38, 59, 60, 62, 63, 66, 67, 69, 75, 68, 70, 71, 72, 73, 76, 77, 78, 79, 80, 81, 82, 83, 84, 64, 85, 86, 88]
90 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(1) r_4_4_4_16(float* data0_64, float* data1_64, float* data2_64, float* data3_4, float* data4_4, float* data5_4) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx3 = 0; Lidx3 < 16; Lidx3++) {\n      float val0 = (*(data0_64+((Lidx0<<4)+Lidx3)));\n      *(buf0+0) = ((*(buf0+0))+val0);\n    }\n    *(data3_4+Lidx0) = (*(buf0+0));\n  }\n  for (int Lidx1 = 0; Lidx1 < 4; Lidx1++) {\n    *(buf1+0) = 0.0f;\n    for (int Lidx3_m1 = 0; Lidx3_m1 < 16; Lidx3_m1++) {\n      float val1 = (*(data1_64+((Lidx1<<4)+Lidx3_m1)));\n      *(buf1+0) = ((*(buf1+0))+val1);\n    }\n    *(data4_4+Lidx1) = (*(buf1+0));\n  }\n  for (int Lidx2 = 0; Lidx2 < 4; Lidx2++) {\n    *(buf2+0) = 0.0f;\n    for (int Lidx3_m2 = 0; Lidx3_m2 < 16; Lidx3_m2++) {\n      float val2 = (*(data2_64+((Lidx2<<4)+Lidx3_m2)));\n      *(buf2+0) = ((*(buf2+0))+val2);\n    }\n    *(data5_4+Lidx2) = (*(buf2+0));\n  }\n}"
91 Ops.PROGRAM dtypes.void [88, 89, 90] ProgramInfo(params=(%22, %48, %74, %1, %35, %61), globals=(0, 1, 2, 3, 4, 5), outs=(3, 4, 5), ins=(0, 1, 2), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
92 Ops.SINK dtypes.void [87, 91]

