# tolk D25 D89 D735 golden=f06b2001bb70451725e4a1d418d133a2
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.STACK dtypes.void []
7 Ops.INDEX dtypes.f32 [5, 3]
8 Ops.CONST dtypes.weakfloat [] 0.0
9 Ops.CAST dtypes.f32 [8] dtypes.f32
10 Ops.STORE dtypes.void [7, 9]
11 Ops.CONST dtypes.weakint [] 16
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.RANGE dtypes.i32 [12] (AxisType.WEAK, 101)
14 Ops.AFTER dtypes.f32 [5, 10, 13]
15 Ops.INDEX dtypes.f32 [14, 3]
16 Ops.LOAD dtypes.f32 [15]
17 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
18 Ops.SPECIAL dtypes.i32 [12] "lidx0"
19 Ops.INDEX dtypes.f32 [17, 18]
20 Ops.CONST dtypes.weakint [] 128
21 Ops.PARAM dtypes.f32 [20] ParamArg(slot=0, dtype=dtypes.f32)
22 Ops.INDEX dtypes.f32 [21, 18]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.ADD dtypes.i32 [18, 12]
25 Ops.INDEX dtypes.f32 [21, 24]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.ADD dtypes.f32 [23, 26]
28 Ops.CONST dtypes.weakint [] 32
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.ADD dtypes.i32 [18, 29]
31 Ops.INDEX dtypes.f32 [21, 30]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.ADD dtypes.f32 [27, 32]
34 Ops.CONST dtypes.weakint [] 48
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.ADD dtypes.i32 [18, 35]
37 Ops.INDEX dtypes.f32 [21, 36]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.ADD dtypes.f32 [33, 38]
40 Ops.CONST dtypes.weakint [] 64
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.ADD dtypes.i32 [18, 41]
43 Ops.INDEX dtypes.f32 [21, 42]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.ADD dtypes.f32 [39, 44]
46 Ops.CONST dtypes.weakint [] 80
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.ADD dtypes.i32 [18, 47]
49 Ops.INDEX dtypes.f32 [21, 48]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.ADD dtypes.f32 [45, 50]
52 Ops.CONST dtypes.weakint [] 96
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.ADD dtypes.i32 [18, 53]
55 Ops.INDEX dtypes.f32 [21, 54]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.ADD dtypes.f32 [51, 56]
58 Ops.CONST dtypes.weakint [] 112
59 Ops.CAST dtypes.i32 [58] dtypes.i32
60 Ops.ADD dtypes.i32 [18, 59]
61 Ops.INDEX dtypes.f32 [21, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.ADD dtypes.f32 [57, 62]
64 Ops.STORE dtypes.void [19, 63]
65 Ops.BARRIER dtypes.void [64]
66 Ops.AFTER dtypes.f32 [17, 65]
67 Ops.INDEX dtypes.f32 [66, 13]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.ADD dtypes.f32 [16, 68]
70 Ops.STORE dtypes.void [15, 69]
71 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
72 Ops.INDEX dtypes.f32 [71, 3]
73 Ops.STORE dtypes.void [72, 9]
74 Ops.AFTER dtypes.f32 [71, 73, 13]
75 Ops.INDEX dtypes.f32 [74, 3]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
78 Ops.INDEX dtypes.f32 [77, 18]
79 Ops.MUL dtypes.f32 [23, 23]
80 Ops.MULACC dtypes.f32 [26, 26, 79]
81 Ops.MULACC dtypes.f32 [32, 32, 80]
82 Ops.MULACC dtypes.f32 [38, 38, 81]
83 Ops.MULACC dtypes.f32 [44, 44, 82]
84 Ops.MULACC dtypes.f32 [50, 50, 83]
85 Ops.MULACC dtypes.f32 [56, 56, 84]
86 Ops.MULACC dtypes.f32 [62, 62, 85]
87 Ops.STORE dtypes.void [78, 86]
88 Ops.BARRIER dtypes.void [87]
89 Ops.AFTER dtypes.f32 [77, 88]
90 Ops.INDEX dtypes.f32 [89, 13]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.ADD dtypes.f32 [76, 91]
93 Ops.STORE dtypes.void [75, 92]
94 Ops.AFTER dtypes.void [6, 70, 93]
95 Ops.END dtypes.void [94, 13]
96 Ops.AFTER dtypes.f32 [5, 95]
97 Ops.INDEX dtypes.f32 [96, 3]
98 Ops.LOAD dtypes.f32 [97]
99 Ops.CMPEQ dtypes.bool [18, 3]
100 Ops.STORE dtypes.void [4, 98, 99]
101 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
102 Ops.INDEX dtypes.f32 [101, 3]
103 Ops.AFTER dtypes.f32 [71, 95]
104 Ops.INDEX dtypes.f32 [103, 3]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.STORE dtypes.void [102, 105, 99]
107 Ops.SINK dtypes.void [100, 106] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
108 Ops.STORE dtypes.void [4, 98]
109 Ops.STORE dtypes.void [102, 105]
110 Ops.SINK dtypes.void [108, 109] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=880, lds=2816, mem=520), optimized=True)
111 Ops.IF dtypes.void [99, 4]
112 Ops.ENDIF dtypes.void [111]
113 Ops.IF dtypes.void [99, 102]
114 Ops.ENDIF dtypes.void [113]
115 Ops.LINEAR dtypes.void [20, 21, 0, 1, 101, 5, 71, 11, 17, 77, 12, 18, 22, 23, 24, 25, 26, 28, 29, 30, 31, 32, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 52, 53, 54, 55, 56, 58, 59, 60, 61, 62, 2, 3, 6, 7, 8, 9, 19, 27, 33, 39, 45, 51, 57, 63, 64, 65, 66, 72, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 10, 73, 13, 14, 15, 16, 67, 68, 74, 75, 76, 90, 91, 69, 92, 70, 93, 94, 95, 96, 97, 98, 103, 104, 105, 4, 99, 102, 111, 108, 112, 113, 109, 114, 110]
116 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) parallel_reduce(float* data0_128, float* data1_1, float* data2_1) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[16];\n  __attribute__((shared, aligned(16)))float buf3[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  float val0 = (*(data0_128+lidx0));\n  float val1 = (*(data0_128+(lidx0+16)));\n  float val2 = (*(data0_128+(lidx0+32)));\n  float val3 = (*(data0_128+(lidx0+48)));\n  float val4 = (*(data0_128+(lidx0+64)));\n  float val5 = (*(data0_128+(lidx0+80)));\n  float val6 = (*(data0_128+(lidx0+96)));\n  float val7 = (*(data0_128+(lidx0+112)));\n  *(buf2+lidx0) = (val0+val1+val2+val3+val4+val5+val6+val7);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf3+lidx0) = __builtin_fmaf(val7,val7,__builtin_fmaf(val6,val6,__builtin_fmaf(val5,val5,__builtin_fmaf(val4,val4,__builtin_fmaf(val3,val3,__builtin_fmaf(val2,val2,__builtin_fmaf(val1,val1,(val0*val0))))))));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  *(buf1+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val8 = (*(buf2+Lidx101));\n    float val9 = (*(buf3+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val8);\n    *(buf1+0) = ((*(buf1+0))+val9);\n  }\n  bool alu9 = (lidx0==0);\n  if (alu9) {\n    *(data1_1+0) = (*(buf0+0));\n  }\n  if (alu9) {\n    *(data2_1+0) = (*(buf1+0));\n  }\n}"
117 Ops.PROGRAM dtypes.void [110, 115, 116] ProgramInfo(local_size=(16, 1, 1), params=(%21, %1, %101), globals=(0, 1, 2), outs=(1, 2), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
118 Ops.SINK dtypes.void [107, 117]

