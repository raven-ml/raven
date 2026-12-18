# tolk D89 golden=2e22ac8db47a6e1201c511a736b3d2e3
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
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
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
17 Ops.SPECIAL dtypes.i32 [15] "lidx0"
18 Ops.AFTER dtypes.f32 [16, 17, 3]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.STORE dtypes.void [19, 12]
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.RANGE dtypes.i32 [22] (AxisType.WEAK, 0)
24 Ops.AFTER dtypes.f32 [16, 20, 23]
25 Ops.INDEX dtypes.f32 [24, 9]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.CONST dtypes.weakint [] 4096
28 Ops.PARAM dtypes.f32 [27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.SHL dtypes.i32 [23, 22]
30 Ops.ADD dtypes.i32 [29, 17]
31 Ops.CONST dtypes.weakint [] 6
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.SHL dtypes.i32 [3, 32]
34 Ops.ADD dtypes.i32 [30, 33]
35 Ops.INDEX dtypes.f32 [28, 34]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.ADD dtypes.f32 [26, 36]
38 Ops.STORE dtypes.void [25, 37]
39 Ops.END dtypes.void [38, 23]
40 Ops.AFTER dtypes.i32 [15, 39]
41 Ops.RANGE dtypes.i32 [40] (AxisType.WEAK, 102)
42 Ops.AFTER dtypes.f32 [6, 13, 41]
43 Ops.INDEX dtypes.f32 [42, 9]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
46 Ops.INDEX dtypes.f32 [45, 17]
47 Ops.AFTER dtypes.f32 [16, 39]
48 Ops.INDEX dtypes.f32 [47, 9]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.STORE dtypes.void [46, 49]
51 Ops.BARRIER dtypes.void [50]
52 Ops.AFTER dtypes.f32 [45, 51]
53 Ops.INDEX dtypes.f32 [52, 41]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.ADD dtypes.f32 [44, 54]
56 Ops.STORE dtypes.void [43, 55]
57 Ops.END dtypes.void [56, 41]
58 Ops.AFTER dtypes.f32 [6, 57]
59 Ops.INDEX dtypes.f32 [58, 9]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.CMPEQ dtypes.bool [17, 9]
62 Ops.STORE dtypes.void [4, 60, 61]
63 Ops.SINK dtypes.void [62] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), optimized=True)
64 Ops.STORE dtypes.void [4, 60]
65 Ops.SINK dtypes.void [64] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=21504, lds=90112, mem=16640), optimized=True)
66 Ops.IF dtypes.void [61, 4]
67 Ops.ENDIF dtypes.void [66]
68 Ops.LINEAR dtypes.void [0, 1, 27, 28, 5, 6, 16, 14, 45, 2, 3, 8, 9, 11, 12, 15, 17, 18, 19, 21, 22, 31, 32, 33, 20, 23, 24, 25, 26, 29, 30, 34, 35, 36, 37, 38, 39, 47, 48, 49, 7, 10, 40, 46, 50, 51, 52, 13, 41, 42, 43, 44, 53, 54, 55, 56, 57, 58, 59, 60, 4, 61, 66, 64, 67, 65]
69 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(16) r_64_16_4(float* data0_64, float* data1_4096) {\n  float buf0[1];\n  float buf1[1];\n  __shared__ __align__(16) float buf2[16];\n  int gidx0 = blockIdx.x; /* 64 */\n  int lidx0 = threadIdx.x; /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    float val0 = (*(data1_4096+((Lidx0<<4)+lidx0+(gidx0<<6))));\n    *(buf1+0) = ((*(buf1+0))+val0);\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  __syncthreads();\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val1 = (*(buf2+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val1);\n  }\n  if ((lidx0==0)) {\n    *(data0_64+gidx0) = (*(buf0+0));\n  }\n}"
70 Ops.PROGRAM dtypes.void [65, 68, 69] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %28), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
71 Ops.SINK dtypes.void [63, 70]

