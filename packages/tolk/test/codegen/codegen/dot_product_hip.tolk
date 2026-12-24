# tolk D25 D89 D563 D735 golden=9bb3862fc3663d9606fee4d3f273225c
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
10 Ops.CMPEQ dtypes.bool [4, 7]
11 Ops.CAST dtypes.i32 [0] dtypes.i32
12 Ops.WHERE dtypes.i32 [10, 11, 7]
13 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
14 Ops.INDEX dtypes.f32 [13, 4]
15 Ops.CONST dtypes.weakint [] 128
16 Ops.PARAM dtypes.f32 [15] ParamArg(slot=0, dtype=dtypes.f32)
17 Ops.CONST dtypes.weakint [] 112
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.ADD dtypes.i32 [4, 18]
20 Ops.INDEX dtypes.f32 [16, 19]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.PARAM dtypes.f32 [15] ParamArg(slot=1, dtype=dtypes.f32)
23 Ops.INDEX dtypes.f32 [22, 19]
24 Ops.LOAD dtypes.f32 [23]
25 Ops.CONST dtypes.weakint [] 96
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.ADD dtypes.i32 [4, 26]
28 Ops.INDEX dtypes.f32 [16, 27]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.INDEX dtypes.f32 [22, 27]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.CONST dtypes.weakint [] 80
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.ADD dtypes.i32 [4, 33]
35 Ops.INDEX dtypes.f32 [16, 34]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.INDEX dtypes.f32 [22, 34]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.CONST dtypes.weakint [] 64
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [4, 40]
42 Ops.INDEX dtypes.f32 [16, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.INDEX dtypes.f32 [22, 41]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.CONST dtypes.weakint [] 48
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.ADD dtypes.i32 [4, 47]
49 Ops.INDEX dtypes.f32 [16, 48]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.INDEX dtypes.f32 [22, 48]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CONST dtypes.weakint [] 32
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.ADD dtypes.i32 [4, 54]
56 Ops.INDEX dtypes.f32 [16, 55]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.INDEX dtypes.f32 [22, 55]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.ADD dtypes.i32 [4, 3]
61 Ops.INDEX dtypes.f32 [16, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.INDEX dtypes.f32 [22, 60]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.INDEX dtypes.f32 [16, 4]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.INDEX dtypes.f32 [22, 4]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.MUL dtypes.f32 [66, 68]
70 Ops.MULACC dtypes.f32 [62, 64, 69]
71 Ops.MULACC dtypes.f32 [57, 59, 70]
72 Ops.MULACC dtypes.f32 [50, 52, 71]
73 Ops.MULACC dtypes.f32 [43, 45, 72]
74 Ops.MULACC dtypes.f32 [36, 38, 73]
75 Ops.MULACC dtypes.f32 [29, 31, 74]
76 Ops.MULACC dtypes.f32 [21, 24, 75]
77 Ops.STORE dtypes.void [14, 76]
78 Ops.BARRIER dtypes.void [77]
79 Ops.AFTER dtypes.i32 [12, 4, 78]
80 Ops.RANGE dtypes.i32 [79] (AxisType.LOOP, 102)
81 Ops.AFTER dtypes.f32 [9, 80]
82 Ops.INDEX dtypes.f32 [81, 7]
83 Ops.CONST dtypes.weakfloat [] 0.0
84 Ops.CAST dtypes.f32 [83] dtypes.f32
85 Ops.STORE dtypes.void [82, 84]
86 Ops.AFTER dtypes.i32 [3, 80]
87 Ops.AFTER dtypes.i32 [86, 80]
88 Ops.RANGE dtypes.i32 [87] (AxisType.WEAK, 101)
89 Ops.AFTER dtypes.f32 [9, 85, 88]
90 Ops.INDEX dtypes.f32 [89, 7]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.AFTER dtypes.f32 [13, 78]
93 Ops.INDEX dtypes.f32 [92, 88]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.ADD dtypes.f32 [91, 94]
96 Ops.STORE dtypes.void [90, 95]
97 Ops.END dtypes.void [96, 88]
98 Ops.AFTER dtypes.f32 [9, 97]
99 Ops.INDEX dtypes.f32 [98, 7]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.STORE dtypes.void [8, 100]
102 Ops.END dtypes.void [101, 80]
103 Ops.SINK dtypes.void [102] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
104 Ops.IF dtypes.void [10]
105 Ops.ENDIF dtypes.void [104]
106 Ops.SINK dtypes.void [105] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=512, lds=2176, mem=1028), optimized=True)
107 Ops.AFTER dtypes.i32 [7, 104]
108 Ops.AFTER dtypes.f32 [9, 107]
109 Ops.INDEX dtypes.f32 [108, 7]
110 Ops.AFTER dtypes.i32 [3, 107]
111 Ops.AFTER dtypes.i32 [110, 107]
112 Ops.STORE dtypes.void [109, 84]
113 Ops.RANGE dtypes.i32 [111] (AxisType.WEAK, 101)
114 Ops.AFTER dtypes.f32 [9, 112, 113]
115 Ops.INDEX dtypes.f32 [114, 7]
116 Ops.LOAD dtypes.f32 [115]
117 Ops.INDEX dtypes.f32 [92, 113]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.ADD dtypes.f32 [116, 118]
120 Ops.STORE dtypes.void [115, 119]
121 Ops.END dtypes.void [120, 113]
122 Ops.AFTER dtypes.f32 [9, 121]
123 Ops.INDEX dtypes.f32 [122, 7]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.STORE dtypes.void [8, 124]
126 Ops.LINEAR dtypes.void [15, 16, 22, 0, 1, 9, 2, 13, 3, 4, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 5, 6, 7, 8, 10, 14, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 83, 84, 92, 6, 7, 104, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 105, 106]
127 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) dot_product(float* data0_128, float* data1_128, float* data2_1) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = (lidx0+112);\n  float val0 = (*(data0_128+alu0));\n  float val1 = (*(data1_128+alu0));\n  int alu1 = (lidx0+96);\n  float val2 = (*(data0_128+alu1));\n  float val3 = (*(data1_128+alu1));\n  int alu2 = (lidx0+80);\n  float val4 = (*(data0_128+alu2));\n  float val5 = (*(data1_128+alu2));\n  int alu3 = (lidx0+64);\n  float val6 = (*(data0_128+alu3));\n  float val7 = (*(data1_128+alu3));\n  int alu4 = (lidx0+48);\n  float val8 = (*(data0_128+alu4));\n  float val9 = (*(data1_128+alu4));\n  int alu5 = (lidx0+32);\n  float val10 = (*(data0_128+alu5));\n  float val11 = (*(data1_128+alu5));\n  int alu6 = (lidx0+16);\n  float val12 = (*(data0_128+alu6));\n  float val13 = (*(data1_128+alu6));\n  float val14 = (*(data0_128+lidx0));\n  float val15 = (*(data1_128+lidx0));\n  *(buf1+lidx0) = __builtin_fmaf(val0,val1,__builtin_fmaf(val2,val3,__builtin_fmaf(val4,val5,__builtin_fmaf(val6,val7,__builtin_fmaf(val8,val9,__builtin_fmaf(val10,val11,__builtin_fmaf(val12,val13,(val14*val15))))))));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val16 = (*(buf1+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val16);\n    }\n    *(data2_1+0) = (*(buf0+0));\n  }\n}"
128 Ops.PROGRAM dtypes.void [106, 126, 127] ProgramInfo(local_size=(16, 1, 1), params=(%16, %22, %1), globals=(0, 1, 2), outs=(2,), ins=(0, 1), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
129 Ops.SINK dtypes.void [103, 128]

