# tolk D89 D563
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 64
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.AFTER dtypes.f32 [2, 5]
7 Ops.SPECIAL dtypes.i32 [4] "gidx0"
8 Ops.CONST dtypes.weakint [] 2
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 4
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.SHRINK dtypes.f32 [6, 10, 12]
14 Ops.BUFFER dtypes.f32 [3] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
15 Ops.CONST dtypes.weakint [] 0
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.CMPEQ dtypes.bool [5, 16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.WHERE dtypes.i32 [17, 19, 16]
21 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
22 Ops.CONST dtypes.weakint [] 3
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.SHL dtypes.i32 [5, 23]
25 Ops.SHRINK dtypes.f32 [21, 24, 12]
26 Ops.CONST dtypes.weakint [] 16
27 Ops.PARAM dtypes.f32 [26] ParamArg(slot=1, dtype=dtypes.f32)
28 Ops.INDEX dtypes.f32 [27, 5]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CONST dtypes.weakint [] 256
31 Ops.PARAM dtypes.f32 [30] ParamArg(slot=2, dtype=dtypes.f32)
32 Ops.CONST dtypes.weakint [] 5
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.SHL dtypes.i32 [7, 33]
35 Ops.ADD dtypes.i32 [34, 5]
36 Ops.INDEX dtypes.f32 [31, 35]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.MUL dtypes.f32 [29, 37]
39 Ops.ADD dtypes.i32 [5, 4]
40 Ops.INDEX dtypes.f32 [27, 39]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.MUL dtypes.f32 [41, 37]
43 Ops.ADD dtypes.i32 [35, 4]
44 Ops.INDEX dtypes.f32 [31, 43]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.MUL dtypes.f32 [29, 45]
47 Ops.MUL dtypes.f32 [41, 45]
48 Ops.STACK dtypes.f32 [38, 42, 46, 47]
49 Ops.STORE dtypes.void [25, 48]
50 Ops.ADD dtypes.i32 [24, 12]
51 Ops.SHRINK dtypes.f32 [21, 50, 12]
52 Ops.CAST dtypes.i32 [26] dtypes.i32
53 Ops.ADD dtypes.i32 [35, 52]
54 Ops.INDEX dtypes.f32 [31, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.MUL dtypes.f32 [29, 55]
57 Ops.MUL dtypes.f32 [41, 55]
58 Ops.CONST dtypes.weakint [] 24
59 Ops.CAST dtypes.i32 [58] dtypes.i32
60 Ops.ADD dtypes.i32 [35, 59]
61 Ops.INDEX dtypes.f32 [31, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.MUL dtypes.f32 [29, 62]
64 Ops.MUL dtypes.f32 [41, 62]
65 Ops.STACK dtypes.f32 [56, 57, 63, 64]
66 Ops.STORE dtypes.void [51, 65]
67 Ops.AFTER dtypes.void [0, 49, 66]
68 Ops.BARRIER dtypes.void [67]
69 Ops.AFTER dtypes.i32 [20, 7, 5, 68]
70 Ops.RANGE dtypes.i32 [69] (AxisType.LOOP, 105)
71 Ops.AFTER dtypes.f32 [14, 7, 70]
72 Ops.INDEX dtypes.f32 [71, 16]
73 Ops.CONST dtypes.weakfloat [] 0.0
74 Ops.CAST dtypes.f32 [73] dtypes.f32
75 Ops.STORE dtypes.void [72, 74]
76 Ops.INDEX dtypes.f32 [71, 19]
77 Ops.STORE dtypes.void [76, 74]
78 Ops.INDEX dtypes.f32 [71, 9]
79 Ops.STORE dtypes.void [78, 74]
80 Ops.INDEX dtypes.f32 [71, 23]
81 Ops.STORE dtypes.void [80, 74]
82 Ops.INDEX dtypes.f32 [71, 12]
83 Ops.STORE dtypes.void [82, 74]
84 Ops.INDEX dtypes.f32 [71, 33]
85 Ops.STORE dtypes.void [84, 74]
86 Ops.CONST dtypes.weakint [] 6
87 Ops.CAST dtypes.i32 [86] dtypes.i32
88 Ops.INDEX dtypes.f32 [71, 87]
89 Ops.STORE dtypes.void [88, 74]
90 Ops.CONST dtypes.weakint [] 7
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.INDEX dtypes.f32 [71, 91]
93 Ops.STORE dtypes.void [92, 74]
94 Ops.AFTER dtypes.i32 [4, 70]
95 Ops.AFTER dtypes.i32 [94, 70]
96 Ops.RANGE dtypes.i32 [95] (AxisType.WEAK, 104)
97 Ops.AFTER dtypes.f32 [14, 75, 77, 79, 81, 83, 85, 89, 93, 96]
98 Ops.INDEX dtypes.f32 [97, 16]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.AFTER dtypes.f32 [21, 68]
101 Ops.SHL dtypes.i32 [96, 23]
102 Ops.SHRINK dtypes.f32 [100, 101, 12]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.INDEX dtypes.f32 [103, 16]
105 Ops.ADD dtypes.f32 [99, 104]
106 Ops.STORE dtypes.void [98, 105]
107 Ops.INDEX dtypes.f32 [97, 19]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.INDEX dtypes.f32 [103, 19]
110 Ops.ADD dtypes.f32 [108, 109]
111 Ops.STORE dtypes.void [107, 110]
112 Ops.INDEX dtypes.f32 [97, 9]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.INDEX dtypes.f32 [103, 9]
115 Ops.ADD dtypes.f32 [113, 114]
116 Ops.STORE dtypes.void [112, 115]
117 Ops.INDEX dtypes.f32 [97, 23]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.INDEX dtypes.f32 [103, 23]
120 Ops.ADD dtypes.f32 [118, 119]
121 Ops.STORE dtypes.void [117, 120]
122 Ops.INDEX dtypes.f32 [97, 12]
123 Ops.LOAD dtypes.f32 [122]
124 Ops.ADD dtypes.i32 [101, 12]
125 Ops.SHRINK dtypes.f32 [100, 124, 12]
126 Ops.LOAD dtypes.f32 [125]
127 Ops.INDEX dtypes.f32 [126, 16]
128 Ops.ADD dtypes.f32 [123, 127]
129 Ops.STORE dtypes.void [122, 128]
130 Ops.INDEX dtypes.f32 [97, 33]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.INDEX dtypes.f32 [126, 19]
133 Ops.ADD dtypes.f32 [131, 132]
134 Ops.STORE dtypes.void [130, 133]
135 Ops.INDEX dtypes.f32 [97, 87]
136 Ops.LOAD dtypes.f32 [135]
137 Ops.INDEX dtypes.f32 [126, 9]
138 Ops.ADD dtypes.f32 [136, 137]
139 Ops.STORE dtypes.void [135, 138]
140 Ops.INDEX dtypes.f32 [97, 91]
141 Ops.LOAD dtypes.f32 [140]
142 Ops.INDEX dtypes.f32 [126, 23]
143 Ops.ADD dtypes.f32 [141, 142]
144 Ops.STORE dtypes.void [140, 143]
145 Ops.AFTER dtypes.void [0, 106, 111, 116, 121, 129, 134, 139, 144]
146 Ops.END dtypes.void [145, 96]
147 Ops.AFTER dtypes.f32 [14, 146]
148 Ops.INDEX dtypes.f32 [147, 16]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.INDEX dtypes.f32 [147, 9]
151 Ops.LOAD dtypes.f32 [150]
152 Ops.INDEX dtypes.f32 [147, 12]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.INDEX dtypes.f32 [147, 87]
155 Ops.LOAD dtypes.f32 [154]
156 Ops.STACK dtypes.f32 [149, 151, 153, 155]
157 Ops.STORE dtypes.void [13, 156]
158 Ops.CONST dtypes.weakint [] 32
159 Ops.CAST dtypes.i32 [158] dtypes.i32
160 Ops.ADD dtypes.i32 [10, 159]
161 Ops.SHRINK dtypes.f32 [6, 160, 12]
162 Ops.INDEX dtypes.f32 [147, 19]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.INDEX dtypes.f32 [147, 23]
165 Ops.LOAD dtypes.f32 [164]
166 Ops.INDEX dtypes.f32 [147, 33]
167 Ops.LOAD dtypes.f32 [166]
168 Ops.INDEX dtypes.f32 [147, 91]
169 Ops.LOAD dtypes.f32 [168]
170 Ops.STACK dtypes.f32 [163, 165, 167, 169]
171 Ops.STORE dtypes.void [161, 170]
172 Ops.AFTER dtypes.void [0, 157, 171]
173 Ops.END dtypes.void [172, 70]
174 Ops.AFTER dtypes.void [0, 173, 173]
175 Ops.SINK dtypes.void [174] KernelInfo(name="r_8_8_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
176 Ops.SINK dtypes.void [174] KernelInfo(name="r_8_8_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=4736, lds=21792, mem=1344), optimized=True)
177 Ops.LINEAR dtypes.void [1, 2, 26, 27, 30, 31, 3, 14, 21, 4, 5, 28, 29, 7, 32, 33, 34, 35, 36, 37, 39, 40, 41, 43, 44, 45, 52, 53, 54, 55, 58, 59, 60, 61, 62, 0, 6, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 38, 42, 46, 47, 48, 50, 51, 56, 57, 63, 64, 65, 49, 66, 67, 68, 69, 73, 74, 86, 87, 90, 91, 100, 158, 159, 160, 161, 70, 71, 72, 76, 78, 80, 82, 84, 88, 92, 94, 95, 75, 77, 79, 81, 83, 85, 89, 93, 96, 97, 98, 99, 101, 102, 103, 107, 108, 112, 113, 117, 118, 122, 123, 124, 125, 126, 130, 131, 135, 136, 140, 141, 104, 105, 109, 110, 114, 115, 119, 120, 127, 128, 132, 133, 137, 138, 142, 143, 106, 111, 116, 121, 129, 134, 139, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 162, 163, 164, 165, 166, 167, 168, 169, 156, 170, 157, 171, 172, 173, 174, 176]
178 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) r_8_8_2_4(float* data0_64, float* data1_16, float* data2_256) {\n  float buf0[8];\n  __attribute__((shared, aligned(16)))float buf1[64];\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  float val0 = (*(data1_16+lidx0));\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  float val1 = (*(data2_256+alu0));\n  float val2 = (*(data1_16+(lidx0+8)));\n  float val3 = (*(data2_256+(alu0+8)));\n  float val4 = (*(data2_256+(alu0+16)));\n  float val5 = (*(data2_256+(alu0+24)));\n  int alu1 = (gidx0<<2);\n  int alu2 = ((lidx0==0)?1:0);\n  int alu3 = (lidx0<<3);\n  *((float4*)((buf1+alu3))) = make_float4((val0*val1),(val2*val1),(val0*val3),(val2*val3));\n  *((float4*)((buf1+(alu3+4)))) = make_float4((val0*val4),(val2*val4),(val0*val5),(val2*val5));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  for (int Lidx105 = 0; Lidx105 < alu2; Lidx105++) {\n    *(buf0+0) = 0.0f;\n    *(buf0+1) = 0.0f;\n    *(buf0+2) = 0.0f;\n    *(buf0+3) = 0.0f;\n    *(buf0+4) = 0.0f;\n    *(buf0+5) = 0.0f;\n    *(buf0+6) = 0.0f;\n    *(buf0+7) = 0.0f;\n    for (int Lidx104 = 0; Lidx104 < 8; Lidx104++) {\n      int alu15 = (Lidx104<<3);\n      float4 val6 = (*((float4*)((buf1+alu15))));\n      float4 val7 = (*((float4*)((buf1+(alu15+4)))));\n      *(buf0+0) = ((*(buf0+0))+val6.x);\n      *(buf0+1) = ((*(buf0+1))+val6.y);\n      *(buf0+2) = ((*(buf0+2))+val6.z);\n      *(buf0+3) = ((*(buf0+3))+val6.w);\n      *(buf0+4) = ((*(buf0+4))+val7.x);\n      *(buf0+5) = ((*(buf0+5))+val7.y);\n      *(buf0+6) = ((*(buf0+6))+val7.z);\n      *(buf0+7) = ((*(buf0+7))+val7.w);\n    }\n    *((float4*)((data0_64+alu1))) = make_float4((*(buf0+0)),(*(buf0+2)),(*(buf0+4)),(*(buf0+6)));\n    *((float4*)((data0_64+(alu1+32)))) = make_float4((*(buf0+1)),(*(buf0+3)),(*(buf0+5)),(*(buf0+7)));\n  }\n}"
179 Ops.PROGRAM dtypes.void [176, 177, 178] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 1, 1), params=(%2, %27, %31), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
180 Ops.SINK dtypes.void [175, 179]

