# tolk D563 golden=22f25560176071a7eae76026b68c56c5
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "gidx0"
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPEQ dtypes.bool [4, 12]
14 Ops.CAST dtypes.i32 [9] dtypes.i32
15 Ops.WHERE dtypes.i32 [13, 14, 12]
16 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.CONST dtypes.weakint [] 32
19 Ops.PARAM dtypes.f32 [18] ParamArg(slot=1, dtype=dtypes.f32)
20 Ops.CONST dtypes.weakint [] 3
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [7, 21]
23 Ops.ADD dtypes.i32 [22, 4]
24 Ops.INDEX dtypes.f32 [19, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.STORE dtypes.void [17, 25]
27 Ops.BARRIER dtypes.void [26]
28 Ops.AFTER dtypes.i32 [15, 7, 4, 27]
29 Ops.RANGE dtypes.i32 [28] (AxisType.LOOP, 102)
30 Ops.AFTER dtypes.f32 [10, 7, 29]
31 Ops.INDEX dtypes.f32 [30, 12]
32 Ops.CONST dtypes.weakfloat [] 0.0
33 Ops.CAST dtypes.f32 [32] dtypes.f32
34 Ops.STORE dtypes.void [31, 33]
35 Ops.AFTER dtypes.i32 [3, 29]
36 Ops.AFTER dtypes.i32 [35, 29]
37 Ops.RANGE dtypes.i32 [36] (AxisType.WEAK, 101)
38 Ops.AFTER dtypes.f32 [10, 34, 37]
39 Ops.INDEX dtypes.f32 [38, 12]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.AFTER dtypes.f32 [16, 27]
42 Ops.INDEX dtypes.f32 [41, 37]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.ADD dtypes.f32 [40, 43]
45 Ops.STORE dtypes.void [39, 44]
46 Ops.END dtypes.void [45, 37]
47 Ops.AFTER dtypes.f32 [10, 46]
48 Ops.INDEX dtypes.f32 [47, 12]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.STORE dtypes.void [8, 49]
51 Ops.END dtypes.void [50, 29]
52 Ops.SINK dtypes.void [51] KernelInfo(name="r_4_8", optimized=True)
53 Ops.IF dtypes.void [13]
54 Ops.ENDIF dtypes.void [53]
55 Ops.SINK dtypes.void [54] KernelInfo(name="r_4_8", estimates=Estimates(ops=288, lds=1408, mem=144), optimized=True)
56 Ops.AFTER dtypes.i32 [12, 53]
57 Ops.AFTER dtypes.f32 [10, 7, 56]
58 Ops.INDEX dtypes.f32 [57, 12]
59 Ops.AFTER dtypes.i32 [3, 56]
60 Ops.AFTER dtypes.i32 [59, 56]
61 Ops.STORE dtypes.void [58, 33]
62 Ops.RANGE dtypes.i32 [60] (AxisType.WEAK, 101)
63 Ops.AFTER dtypes.f32 [10, 61, 62]
64 Ops.INDEX dtypes.f32 [63, 12]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.INDEX dtypes.f32 [41, 62]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.ADD dtypes.f32 [65, 67]
69 Ops.STORE dtypes.void [64, 68]
70 Ops.END dtypes.void [69, 62]
71 Ops.AFTER dtypes.f32 [10, 70]
72 Ops.INDEX dtypes.f32 [71, 12]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.STORE dtypes.void [8, 73]
75 Ops.LINEAR dtypes.void [0, 1, 18, 19, 9, 10, 2, 16, 3, 4, 6, 7, 20, 21, 22, 23, 24, 25, 5, 8, 11, 12, 13, 17, 26, 27, 32, 33, 41, 11, 12, 53, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 54, 55]
76 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) r_4_8(float* data0_4, float* data1_32) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[8];\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  int gidx0 = __ockl_get_group_id(0); /* 4 */\n  float val0 = (*(data1_32+((gidx0<<3)+lidx0)));\n  *(buf1+lidx0) = val0;\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 8; Lidx101++) {\n      float val1 = (*(buf1+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val1);\n    }\n    *(data0_4+gidx0) = (*(buf0+0));\n  }\n}"
77 Ops.PROGRAM dtypes.void [55, 75, 76] ProgramInfo(global_size=(4, 1, 1), local_size=(8, 1, 1), params=(%1, %19), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
78 Ops.SINK dtypes.void [52, 77]

