# tolk D563 golden=62a0f5e25d33db9c332535d7756b2b4e
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx0"
4 Ops.CONST dtypes.weakint [] 8
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SPECIAL dtypes.i32 [5] "lidx1"
7 Ops.AFTER dtypes.f32 [1, 3, 6]
8 Ops.SPECIAL dtypes.i32 [2] "gidx0"
9 Ops.INDEX dtypes.f32 [7, 8]
10 Ops.CONST dtypes.weakint [] 1
11 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.CMPEQ dtypes.bool [3, 13]
15 Ops.CMPEQ dtypes.bool [6, 13]
16 Ops.AND dtypes.bool [14, 15]
17 Ops.CAST dtypes.i32 [10] dtypes.i32
18 Ops.WHERE dtypes.i32 [16, 17, 13]
19 Ops.CONST dtypes.weakint [] 32
20 Ops.BUFFER dtypes.f32 [19] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
21 Ops.CONST dtypes.weakint [] 3
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.SHL dtypes.i32 [3, 22]
24 Ops.ADD dtypes.i32 [23, 6]
25 Ops.INDEX dtypes.f32 [20, 24]
26 Ops.CONST dtypes.weakint [] 128
27 Ops.PARAM dtypes.f32 [26] ParamArg(slot=1, dtype=dtypes.f32)
28 Ops.CONST dtypes.weakint [] 5
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.SHL dtypes.i32 [8, 29]
31 Ops.ADD dtypes.i32 [24, 30]
32 Ops.INDEX dtypes.f32 [27, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.STORE dtypes.void [25, 33]
35 Ops.BARRIER dtypes.void [34]
36 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
37 Ops.INDEX dtypes.f32 [36, 3]
38 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
39 Ops.AFTER dtypes.f32 [38, 3, 8]
40 Ops.INDEX dtypes.f32 [39, 13]
41 Ops.CONST dtypes.weakfloat [] 0.0
42 Ops.CAST dtypes.f32 [41] dtypes.f32
43 Ops.STORE dtypes.void [40, 42]
44 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 102)
45 Ops.AFTER dtypes.f32 [38, 43, 44]
46 Ops.INDEX dtypes.f32 [45, 13]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.AFTER dtypes.f32 [20, 35]
49 Ops.ADD dtypes.i32 [23, 44]
50 Ops.INDEX dtypes.f32 [48, 49]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.ADD dtypes.f32 [47, 51]
53 Ops.STORE dtypes.void [46, 52]
54 Ops.END dtypes.void [53, 44]
55 Ops.AFTER dtypes.f32 [38, 54]
56 Ops.INDEX dtypes.f32 [55, 13]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.STORE dtypes.void [37, 57]
59 Ops.BARRIER dtypes.void [58]
60 Ops.AFTER dtypes.i32 [18, 8, 3, 6, 35, 59]
61 Ops.AFTER dtypes.i32 [60, 54]
62 Ops.RANGE dtypes.i32 [61] (AxisType.LOOP, 103)
63 Ops.AFTER dtypes.f32 [11, 8, 62]
64 Ops.INDEX dtypes.f32 [63, 13]
65 Ops.STORE dtypes.void [64, 42]
66 Ops.AFTER dtypes.i32 [2, 62]
67 Ops.AFTER dtypes.i32 [66, 62]
68 Ops.RANGE dtypes.i32 [67] (AxisType.WEAK, 101)
69 Ops.AFTER dtypes.f32 [11, 65, 68]
70 Ops.INDEX dtypes.f32 [69, 13]
71 Ops.LOAD dtypes.f32 [70]
72 Ops.AFTER dtypes.f32 [36, 59]
73 Ops.INDEX dtypes.f32 [72, 68]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.ADD dtypes.f32 [71, 74]
76 Ops.STORE dtypes.void [70, 75]
77 Ops.END dtypes.void [76, 68]
78 Ops.AFTER dtypes.f32 [11, 77]
79 Ops.INDEX dtypes.f32 [78, 13]
80 Ops.LOAD dtypes.f32 [79]
81 Ops.STORE dtypes.void [9, 80]
82 Ops.END dtypes.void [81, 62]
83 Ops.SINK dtypes.void [82] KernelInfo(name="r_4_4_8", optimized=True)
84 Ops.IF dtypes.void [16]
85 Ops.ENDIF dtypes.void [84]
86 Ops.SINK dtypes.void [85] KernelInfo(name="r_4_4_8", estimates=Estimates(ops=1920, lds=8192, mem=528), optimized=True)
87 Ops.AFTER dtypes.i32 [13, 84]
88 Ops.AFTER dtypes.f32 [11, 8, 87]
89 Ops.INDEX dtypes.f32 [88, 13]
90 Ops.AFTER dtypes.i32 [2, 87]
91 Ops.AFTER dtypes.i32 [90, 87]
92 Ops.STORE dtypes.void [89, 42]
93 Ops.RANGE dtypes.i32 [91] (AxisType.WEAK, 101)
94 Ops.AFTER dtypes.f32 [11, 92, 93]
95 Ops.INDEX dtypes.f32 [94, 13]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.INDEX dtypes.f32 [72, 93]
98 Ops.LOAD dtypes.f32 [97]
99 Ops.ADD dtypes.f32 [96, 98]
100 Ops.STORE dtypes.void [95, 99]
101 Ops.END dtypes.void [100, 93]
102 Ops.AFTER dtypes.f32 [11, 101]
103 Ops.INDEX dtypes.f32 [102, 13]
104 Ops.LOAD dtypes.f32 [103]
105 Ops.STORE dtypes.void [9, 104]
106 Ops.LINEAR dtypes.void [0, 1, 26, 27, 10, 11, 38, 19, 20, 36, 2, 3, 4, 5, 6, 8, 21, 22, 23, 24, 28, 29, 30, 31, 32, 33, 12, 13, 25, 34, 35, 39, 40, 41, 42, 48, 43, 44, 45, 46, 47, 49, 50, 51, 52, 53, 54, 55, 56, 57, 7, 9, 14, 15, 16, 37, 58, 59, 72, 12, 13, 84, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 85, 86]
107 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) r_4_4_8(float* data0_4, float* data1_128) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[32];\n  __attribute__((shared, aligned(16)))float buf3[4];\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int lidx1 = __ockl_get_local_id(1); /* 8 */\n  int gidx0 = __ockl_get_group_id(0); /* 4 */\n  int alu0 = (lidx0<<3);\n  int alu1 = (alu0+lidx1);\n  float val0 = (*(data1_128+(alu1+(gidx0<<5))));\n  *(buf2+alu1) = val0;\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf1+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 8; Lidx102++) {\n    float val1 = (*(buf2+(alu0+Lidx102)));\n    *(buf1+0) = ((*(buf1+0))+val1);\n  }\n  *(buf3+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if (((lidx0==0)&(lidx1==0))) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 4; Lidx101++) {\n      float val2 = (*(buf3+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val2);\n    }\n    *(data0_4+gidx0) = (*(buf0+0));\n  }\n}"
108 Ops.PROGRAM dtypes.void [86, 106, 107] ProgramInfo(global_size=(4, 1, 1), local_size=(4, 8, 1), params=(%1, %27), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
109 Ops.SINK dtypes.void [83, 108]

