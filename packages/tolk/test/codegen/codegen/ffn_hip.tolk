# tolk D89 D563 golden=b56c601e17781b69e9e9d6df65d80207
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 128
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 64
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx1"
6 Ops.AFTER dtypes.f32 [2, 5]
7 Ops.CONST dtypes.weakint [] 8
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SPECIAL dtypes.i32 [8] "gidx0"
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SHL dtypes.i32 [9, 11]
13 Ops.SPECIAL dtypes.i32 [8] "lidx0"
14 Ops.ADD dtypes.i32 [12, 13]
15 Ops.INDEX dtypes.f32 [6, 14]
16 Ops.CONST dtypes.weakint [] 2
17 Ops.BUFFER dtypes.f32 [16] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
18 Ops.CONST dtypes.weakint [] 0
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.CMPEQ dtypes.bool [5, 19]
21 Ops.CONST dtypes.weakint [] 1
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.WHERE dtypes.i32 [20, 22, 19]
24 Ops.CONST dtypes.weakint [] 1024
25 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
26 Ops.CONST dtypes.weakint [] 7
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHL dtypes.i32 [13, 27]
29 Ops.SHL dtypes.i32 [5, 22]
30 Ops.ADD dtypes.i32 [28, 29]
31 Ops.CAST dtypes.i32 [16] dtypes.i32
32 Ops.SHRINK dtypes.f32 [25, 30, 31]
33 Ops.PARAM dtypes.f32 [3] ParamArg(slot=1, dtype=dtypes.f32)
34 Ops.INDEX dtypes.f32 [33, 5]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.CONST dtypes.weakint [] 8192
37 Ops.PARAM dtypes.f32 [36] ParamArg(slot=2, dtype=dtypes.f32)
38 Ops.SHL dtypes.i32 [5, 27]
39 Ops.ADD dtypes.i32 [14, 38]
40 Ops.INDEX dtypes.f32 [37, 39]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.MUL dtypes.f32 [35, 41]
43 Ops.ADD dtypes.i32 [39, 8]
44 Ops.INDEX dtypes.f32 [37, 43]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.MUL dtypes.f32 [35, 45]
47 Ops.STACK dtypes.f32 [42, 46]
48 Ops.STORE dtypes.void [32, 47]
49 Ops.AFTER dtypes.void [0, 48]
50 Ops.BARRIER dtypes.void [49]
51 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
52 Ops.SHRINK dtypes.f32 [51, 30, 31]
53 Ops.PARAM dtypes.f32 [36] ParamArg(slot=3, dtype=dtypes.f32)
54 Ops.INDEX dtypes.f32 [53, 39]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.MUL dtypes.f32 [35, 55]
57 Ops.INDEX dtypes.f32 [53, 43]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.MUL dtypes.f32 [35, 58]
60 Ops.STACK dtypes.f32 [56, 59]
61 Ops.STORE dtypes.void [52, 60]
62 Ops.AFTER dtypes.void [0, 61]
63 Ops.BARRIER dtypes.void [62]
64 Ops.AFTER dtypes.i32 [23, 9, 13, 5, 50, 63]
65 Ops.RANGE dtypes.i32 [64] (AxisType.LOOP, 106)
66 Ops.AFTER dtypes.f32 [17, 9, 13, 65]
67 Ops.INDEX dtypes.f32 [66, 19]
68 Ops.CONST dtypes.weakfloat [] 0.0
69 Ops.CAST dtypes.f32 [68] dtypes.f32
70 Ops.STORE dtypes.void [67, 69]
71 Ops.INDEX dtypes.f32 [66, 22]
72 Ops.STORE dtypes.void [71, 69]
73 Ops.AFTER dtypes.i32 [4, 65]
74 Ops.AFTER dtypes.i32 [73, 65]
75 Ops.RANGE dtypes.i32 [74] (AxisType.WEAK, 105)
76 Ops.AFTER dtypes.f32 [17, 70, 72, 75]
77 Ops.INDEX dtypes.f32 [76, 19]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.AFTER dtypes.f32 [25, 50]
80 Ops.SHL dtypes.i32 [75, 22]
81 Ops.ADD dtypes.i32 [28, 80]
82 Ops.SHRINK dtypes.f32 [79, 81, 31]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.INDEX dtypes.f32 [83, 19]
85 Ops.ADD dtypes.f32 [78, 84]
86 Ops.STORE dtypes.void [77, 85]
87 Ops.INDEX dtypes.f32 [76, 22]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.INDEX dtypes.f32 [83, 22]
90 Ops.ADD dtypes.f32 [88, 89]
91 Ops.STORE dtypes.void [87, 90]
92 Ops.BUFFER dtypes.f32 [16] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
93 Ops.AFTER dtypes.f32 [92, 9, 13, 65]
94 Ops.INDEX dtypes.f32 [93, 19]
95 Ops.STORE dtypes.void [94, 69]
96 Ops.INDEX dtypes.f32 [93, 22]
97 Ops.STORE dtypes.void [96, 69]
98 Ops.AFTER dtypes.f32 [92, 95, 97, 75]
99 Ops.INDEX dtypes.f32 [98, 19]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.AFTER dtypes.f32 [51, 63]
102 Ops.SHRINK dtypes.f32 [101, 81, 31]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.INDEX dtypes.f32 [103, 19]
105 Ops.ADD dtypes.f32 [100, 104]
106 Ops.STORE dtypes.void [99, 105]
107 Ops.INDEX dtypes.f32 [98, 22]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.INDEX dtypes.f32 [103, 22]
110 Ops.ADD dtypes.f32 [108, 109]
111 Ops.STORE dtypes.void [107, 110]
112 Ops.AFTER dtypes.void [0, 86, 91, 106, 111]
113 Ops.END dtypes.void [112, 75]
114 Ops.AFTER dtypes.f32 [17, 113]
115 Ops.INDEX dtypes.f32 [114, 19]
116 Ops.LOAD dtypes.f32 [115]
117 Ops.CONST dtypes.weakfloat [] 1.0
118 Ops.CAST dtypes.f32 [117] dtypes.f32
119 Ops.CONST dtypes.weakfloat [] -1.4426950216293335
120 Ops.CAST dtypes.f32 [119] dtypes.f32
121 Ops.MUL dtypes.f32 [116, 120]
122 Ops.EXP2 dtypes.f32 [121]
123 Ops.ADD dtypes.f32 [118, 122]
124 Ops.RECIP dtypes.f32 [123]
125 Ops.MUL dtypes.f32 [116, 124]
126 Ops.AFTER dtypes.f32 [92, 113]
127 Ops.INDEX dtypes.f32 [126, 19]
128 Ops.LOAD dtypes.f32 [127]
129 Ops.MUL dtypes.f32 [125, 128]
130 Ops.STORE dtypes.void [15, 129]
131 Ops.ADD dtypes.i32 [14, 8]
132 Ops.INDEX dtypes.f32 [6, 131]
133 Ops.INDEX dtypes.f32 [114, 22]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.MUL dtypes.f32 [134, 120]
136 Ops.EXP2 dtypes.f32 [135]
137 Ops.ADD dtypes.f32 [118, 136]
138 Ops.RECIP dtypes.f32 [137]
139 Ops.MUL dtypes.f32 [134, 138]
140 Ops.INDEX dtypes.f32 [126, 22]
141 Ops.LOAD dtypes.f32 [140]
142 Ops.MUL dtypes.f32 [139, 141]
143 Ops.STORE dtypes.void [132, 142]
144 Ops.AFTER dtypes.void [0, 130, 143]
145 Ops.END dtypes.void [144, 65]
146 Ops.AFTER dtypes.void [0, 145, 145]
147 Ops.SINK dtypes.void [146] KernelInfo(name="r_8_8_64_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), optimized=True)
148 Ops.SINK dtypes.void [146] KernelInfo(name="r_8_8_64_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), estimates=Estimates(ops=1122304, lds=4358400, mem=66304), optimized=True)
149 Ops.LINEAR dtypes.void [1, 2, 3, 33, 36, 37, 53, 16, 17, 92, 24, 25, 51, 4, 5, 34, 35, 7, 8, 9, 10, 11, 12, 13, 14, 26, 27, 38, 39, 40, 41, 43, 44, 45, 54, 55, 57, 58, 0, 6, 15, 18, 19, 20, 21, 22, 23, 28, 29, 30, 31, 32, 42, 46, 47, 48, 49, 50, 52, 56, 59, 60, 61, 62, 63, 64, 68, 69, 79, 101, 117, 118, 119, 120, 131, 132, 65, 66, 67, 71, 73, 74, 93, 94, 96, 70, 72, 95, 97, 75, 76, 77, 78, 80, 81, 82, 83, 87, 88, 98, 99, 100, 102, 103, 107, 108, 84, 85, 89, 90, 104, 105, 109, 110, 86, 91, 106, 111, 112, 113, 114, 115, 116, 126, 127, 128, 133, 134, 140, 141, 121, 122, 123, 124, 125, 129, 135, 136, 137, 138, 139, 142, 130, 143, 144, 145, 146, 148]
150 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, pure)) float __ocml_exp2_f32(float);\ntypedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 512))) r_8_8_64_2(float* data0_128, float* data1_64, float* data2_8192, float* data3_8192) {\n  float buf0[2];\n  float buf1[2];\n  __attribute__((shared, aligned(16)))float buf2[1024];\n  __attribute__((shared, aligned(16)))float buf3[1024];\n  int lidx1 = __ockl_get_local_id(1); /* 64 */\n  float val0 = (*(data1_64+lidx1));\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<7));\n  float val1 = (*(data2_8192+alu1));\n  int alu2 = (alu1+8);\n  float val2 = (*(data2_8192+alu2));\n  float val3 = (*(data3_8192+alu1));\n  float val4 = (*(data3_8192+alu2));\n  int alu3 = ((lidx1==0)?1:0);\n  int alu4 = (lidx0<<7);\n  int alu5 = (alu4+(lidx1<<1));\n  *((float2*)((buf2+alu5))) = make_float2((val0*val1),(val0*val2));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *((float2*)((buf3+alu5))) = make_float2((val0*val3),(val0*val4));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  for (int Lidx106 = 0; Lidx106 < alu3; Lidx106++) {\n    *(buf0+0) = 0.0f;\n    *(buf0+1) = 0.0f;\n    *(buf1+0) = 0.0f;\n    *(buf1+1) = 0.0f;\n    for (int Lidx105 = 0; Lidx105 < 64; Lidx105++) {\n      int alu14 = (alu4+(Lidx105<<1));\n      float2 val5 = (*((float2*)((buf2+alu14))));\n      float2 val6 = (*((float2*)((buf3+alu14))));\n      *(buf0+0) = ((*(buf0+0))+val5.x);\n      *(buf0+1) = ((*(buf0+1))+val5.y);\n      *(buf1+0) = ((*(buf1+0))+val6.x);\n      *(buf1+1) = ((*(buf1+1))+val6.y);\n    }\n    float val7 = (*(buf0+0));\n    float val8 = (*(buf0+1));\n    *(data0_128+alu0) = (val7*(1/(1.0f+__ocml_exp2_f32((val7*-1.4426950216293335f))))*(*(buf1+0)));\n    *(data0_128+(alu0+8)) = (val8*(1/(1.0f+__ocml_exp2_f32((val8*-1.4426950216293335f))))*(*(buf1+1)));\n  }\n}"
151 Ops.PROGRAM dtypes.void [148, 149, 150] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 64, 1), params=(%2, %33, %37, %53), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
152 Ops.SINK dtypes.void [147, 151]

