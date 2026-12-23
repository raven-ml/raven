# tolk D25 D89 D563 D735 golden=f06b2001bb70451725e4a1d418d133a2
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 1
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 16
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.AFTER dtypes.f32 [2, 5]
7 Ops.CONST dtypes.weakint [] 0
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.INDEX dtypes.f32 [6, 8]
10 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CMPEQ dtypes.bool [5, 8]
12 Ops.CAST dtypes.i32 [1] dtypes.i32
13 Ops.WHERE dtypes.i32 [11, 12, 8]
14 Ops.BUFFER dtypes.f32 [3] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
15 Ops.INDEX dtypes.f32 [14, 5]
16 Ops.CONST dtypes.weakint [] 128
17 Ops.PARAM dtypes.f32 [16] ParamArg(slot=0, dtype=dtypes.f32)
18 Ops.INDEX dtypes.f32 [17, 5]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.ADD dtypes.i32 [5, 4]
21 Ops.INDEX dtypes.f32 [17, 20]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.ADD dtypes.f32 [19, 22]
24 Ops.CONST dtypes.weakint [] 32
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.ADD dtypes.i32 [5, 25]
27 Ops.INDEX dtypes.f32 [17, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [23, 28]
30 Ops.CONST dtypes.weakint [] 48
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [5, 31]
33 Ops.INDEX dtypes.f32 [17, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.ADD dtypes.f32 [29, 34]
36 Ops.CONST dtypes.weakint [] 64
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [5, 37]
39 Ops.INDEX dtypes.f32 [17, 38]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.ADD dtypes.f32 [35, 40]
42 Ops.CONST dtypes.weakint [] 80
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.ADD dtypes.i32 [5, 43]
45 Ops.INDEX dtypes.f32 [17, 44]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.ADD dtypes.f32 [41, 46]
48 Ops.CONST dtypes.weakint [] 96
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.ADD dtypes.i32 [5, 49]
51 Ops.INDEX dtypes.f32 [17, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.ADD dtypes.f32 [47, 52]
54 Ops.CONST dtypes.weakint [] 112
55 Ops.CAST dtypes.i32 [54] dtypes.i32
56 Ops.ADD dtypes.i32 [5, 55]
57 Ops.INDEX dtypes.f32 [17, 56]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.ADD dtypes.f32 [53, 58]
60 Ops.STORE dtypes.void [15, 59]
61 Ops.BARRIER dtypes.void [60]
62 Ops.BUFFER dtypes.f32 [3] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
63 Ops.INDEX dtypes.f32 [62, 5]
64 Ops.MUL dtypes.f32 [19, 19]
65 Ops.MULACC dtypes.f32 [22, 22, 64]
66 Ops.MULACC dtypes.f32 [28, 28, 65]
67 Ops.MULACC dtypes.f32 [34, 34, 66]
68 Ops.MULACC dtypes.f32 [40, 40, 67]
69 Ops.MULACC dtypes.f32 [46, 46, 68]
70 Ops.MULACC dtypes.f32 [52, 52, 69]
71 Ops.MULACC dtypes.f32 [58, 58, 70]
72 Ops.STORE dtypes.void [63, 71]
73 Ops.BARRIER dtypes.void [72]
74 Ops.AFTER dtypes.i32 [13, 5, 61, 73]
75 Ops.RANGE dtypes.i32 [74] (AxisType.LOOP, 102)
76 Ops.AFTER dtypes.f32 [10, 75]
77 Ops.INDEX dtypes.f32 [76, 8]
78 Ops.CONST dtypes.weakfloat [] 0.0
79 Ops.CAST dtypes.f32 [78] dtypes.f32
80 Ops.STORE dtypes.void [77, 79]
81 Ops.AFTER dtypes.i32 [4, 75]
82 Ops.AFTER dtypes.i32 [81, 75]
83 Ops.RANGE dtypes.i32 [82] (AxisType.WEAK, 101)
84 Ops.AFTER dtypes.f32 [10, 80, 83]
85 Ops.INDEX dtypes.f32 [84, 8]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.AFTER dtypes.f32 [14, 61]
88 Ops.INDEX dtypes.f32 [87, 83]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.ADD dtypes.f32 [86, 89]
91 Ops.STORE dtypes.void [85, 90]
92 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
93 Ops.AFTER dtypes.f32 [92, 75]
94 Ops.INDEX dtypes.f32 [93, 8]
95 Ops.STORE dtypes.void [94, 79]
96 Ops.AFTER dtypes.f32 [92, 95, 83]
97 Ops.INDEX dtypes.f32 [96, 8]
98 Ops.LOAD dtypes.f32 [97]
99 Ops.AFTER dtypes.f32 [62, 73]
100 Ops.INDEX dtypes.f32 [99, 83]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.ADD dtypes.f32 [98, 101]
103 Ops.STORE dtypes.void [97, 102]
104 Ops.AFTER dtypes.void [0, 91, 103]
105 Ops.END dtypes.void [104, 83]
106 Ops.AFTER dtypes.f32 [10, 105]
107 Ops.INDEX dtypes.f32 [106, 8]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.STORE dtypes.void [9, 108]
110 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
111 Ops.AFTER dtypes.f32 [110, 5]
112 Ops.INDEX dtypes.f32 [111, 8]
113 Ops.AFTER dtypes.f32 [92, 105]
114 Ops.INDEX dtypes.f32 [113, 8]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.STORE dtypes.void [112, 115]
117 Ops.AFTER dtypes.void [0, 109, 116]
118 Ops.END dtypes.void [117, 75]
119 Ops.SINK dtypes.void [118, 118] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
120 Ops.SINK dtypes.void [118, 118] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=896, lds=2816, mem=520), optimized=True)
121 Ops.LINEAR dtypes.void [16, 17, 1, 2, 110, 10, 92, 3, 14, 62, 4, 5, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 42, 43, 44, 45, 46, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 0, 6, 7, 8, 9, 11, 12, 13, 15, 23, 29, 35, 41, 47, 53, 59, 60, 61, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 78, 79, 87, 99, 111, 112, 75, 76, 77, 81, 82, 93, 94, 80, 95, 83, 84, 85, 86, 88, 89, 96, 97, 98, 100, 101, 90, 102, 91, 103, 104, 105, 106, 107, 108, 113, 114, 115, 109, 116, 117, 118, 120]
122 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) parallel_reduce(float* data0_128, float* data1_1, float* data2_1) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[16];\n  __attribute__((shared, aligned(16)))float buf3[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  float val0 = (*(data0_128+lidx0));\n  float val1 = (*(data0_128+(lidx0+16)));\n  float val2 = (*(data0_128+(lidx0+32)));\n  float val3 = (*(data0_128+(lidx0+48)));\n  float val4 = (*(data0_128+(lidx0+64)));\n  float val5 = (*(data0_128+(lidx0+80)));\n  float val6 = (*(data0_128+(lidx0+96)));\n  float val7 = (*(data0_128+(lidx0+112)));\n  int alu0 = ((lidx0==0)?1:0);\n  *(buf2+lidx0) = (val0+val1+val2+val3+val4+val5+val6+val7);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf3+lidx0) = __builtin_fmaf(val7,val7,__builtin_fmaf(val6,val6,__builtin_fmaf(val5,val5,__builtin_fmaf(val4,val4,__builtin_fmaf(val3,val3,__builtin_fmaf(val2,val2,__builtin_fmaf(val1,val1,(val0*val0))))))));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  for (int Lidx102 = 0; Lidx102 < alu0; Lidx102++) {\n    *(buf0+0) = 0.0f;\n    *(buf1+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val8 = (*(buf2+Lidx101));\n      float val9 = (*(buf3+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val8);\n      *(buf1+0) = ((*(buf1+0))+val9);\n    }\n    *(data1_1+0) = (*(buf0+0));\n    *(data2_1+0) = (*(buf1+0));\n  }\n}"
123 Ops.PROGRAM dtypes.void [120, 121, 122] ProgramInfo(local_size=(16, 1, 1), params=(%17, %2, %110), globals=(0, 1, 2), outs=(1, 2), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
124 Ops.SINK dtypes.void [119, 123]

