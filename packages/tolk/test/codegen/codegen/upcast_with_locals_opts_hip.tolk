# tolk D25 D88 D89 D563 golden=30083dea18e1988ead769214f09927bc
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 128
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.AFTER dtypes.f32 [2, 5]
7 Ops.SPECIAL dtypes.i32 [4] "gidx0"
8 Ops.CONST dtypes.weakint [] 4
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.SPECIAL dtypes.i32 [9] "lidx1"
12 Ops.ADD dtypes.i32 [10, 11]
13 Ops.INDEX dtypes.f32 [6, 12]
14 Ops.CONST dtypes.weakfloat [] 0.0
15 Ops.CAST dtypes.f32 [14] dtypes.f32
16 Ops.BUFFER dtypes.f32 [8] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
17 Ops.CONST dtypes.weakint [] 0
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.CMPEQ dtypes.bool [5, 18]
20 Ops.CONST dtypes.weakint [] 1
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.WHERE dtypes.i32 [19, 21, 18]
23 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
24 Ops.CONST dtypes.weakint [] 2
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.SHL dtypes.i32 [5, 25]
27 Ops.CONST dtypes.weakint [] 5
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.SHL dtypes.i32 [11, 28]
30 Ops.ADD dtypes.i32 [26, 29]
31 Ops.SHRINK dtypes.f32 [23, 30, 9]
32 Ops.BUFFER dtypes.f32 [8] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
33 Ops.AFTER dtypes.f32 [32, 5, 7, 11]
34 Ops.INDEX dtypes.f32 [33, 18]
35 Ops.STORE dtypes.void [34, 15]
36 Ops.INDEX dtypes.f32 [33, 21]
37 Ops.STORE dtypes.void [36, 15]
38 Ops.INDEX dtypes.f32 [33, 25]
39 Ops.STORE dtypes.void [38, 15]
40 Ops.CONST dtypes.weakint [] 3
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.INDEX dtypes.f32 [33, 41]
43 Ops.STORE dtypes.void [42, 15]
44 Ops.CONST dtypes.weakint [] 16
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.RANGE dtypes.i32 [45] (AxisType.WEAK, 0)
47 Ops.AFTER dtypes.f32 [32, 35, 37, 39, 43, 46]
48 Ops.INDEX dtypes.f32 [47, 18]
49 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
50 Ops.SHL dtypes.i32 [46, 41]
51 Ops.ADD dtypes.i32 [50, 5]
52 Ops.INDEX dtypes.f32 [49, 51]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.CONST dtypes.weakint [] 16384
55 Ops.PARAM dtypes.f32 [54] ParamArg(slot=2, dtype=dtypes.f32)
56 Ops.CONST dtypes.weakint [] 7
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.SHL dtypes.i32 [5, 57]
59 Ops.CONST dtypes.weakint [] 10
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.SHL dtypes.i32 [46, 60]
62 Ops.ADD dtypes.i32 [58, 61]
63 Ops.ADD dtypes.i32 [12, 62]
64 Ops.INDEX dtypes.f32 [55, 63]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.LOAD dtypes.f32 [48]
67 Ops.MULACC dtypes.f32 [53, 65, 66]
68 Ops.STORE dtypes.void [48, 67]
69 Ops.INDEX dtypes.f32 [47, 21]
70 Ops.ADD dtypes.i32 [63, 9]
71 Ops.INDEX dtypes.f32 [55, 70]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.LOAD dtypes.f32 [69]
74 Ops.MULACC dtypes.f32 [53, 72, 73]
75 Ops.STORE dtypes.void [69, 74]
76 Ops.INDEX dtypes.f32 [47, 25]
77 Ops.ADD dtypes.i32 [63, 4]
78 Ops.INDEX dtypes.f32 [55, 77]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.LOAD dtypes.f32 [76]
81 Ops.MULACC dtypes.f32 [53, 79, 80]
82 Ops.STORE dtypes.void [76, 81]
83 Ops.INDEX dtypes.f32 [47, 41]
84 Ops.CONST dtypes.weakint [] 12
85 Ops.CAST dtypes.i32 [84] dtypes.i32
86 Ops.ADD dtypes.i32 [63, 85]
87 Ops.INDEX dtypes.f32 [55, 86]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.LOAD dtypes.f32 [83]
90 Ops.MULACC dtypes.f32 [53, 88, 89]
91 Ops.STORE dtypes.void [83, 90]
92 Ops.AFTER dtypes.void [0, 68, 75, 82, 91]
93 Ops.END dtypes.void [92, 46]
94 Ops.AFTER dtypes.f32 [32, 93]
95 Ops.INDEX dtypes.f32 [94, 18]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.INDEX dtypes.f32 [94, 21]
98 Ops.LOAD dtypes.f32 [97]
99 Ops.INDEX dtypes.f32 [94, 25]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.INDEX dtypes.f32 [94, 41]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.STACK dtypes.f32 [96, 98, 100, 102]
104 Ops.STORE dtypes.void [31, 103]
105 Ops.AFTER dtypes.void [0, 104]
106 Ops.BARRIER dtypes.void [105]
107 Ops.AFTER dtypes.i32 [22, 7, 11, 5, 106]
108 Ops.AFTER dtypes.i32 [107, 93]
109 Ops.RANGE dtypes.i32 [108] (AxisType.LOOP, 103)
110 Ops.AFTER dtypes.f32 [16, 7, 11, 109]
111 Ops.INDEX dtypes.f32 [110, 18]
112 Ops.STORE dtypes.void [111, 15]
113 Ops.INDEX dtypes.f32 [110, 21]
114 Ops.STORE dtypes.void [113, 15]
115 Ops.INDEX dtypes.f32 [110, 25]
116 Ops.STORE dtypes.void [115, 15]
117 Ops.INDEX dtypes.f32 [110, 41]
118 Ops.STORE dtypes.void [117, 15]
119 Ops.AFTER dtypes.i32 [4, 109]
120 Ops.AFTER dtypes.i32 [119, 109]
121 Ops.RANGE dtypes.i32 [120] (AxisType.WEAK, 102)
122 Ops.AFTER dtypes.f32 [16, 112, 114, 116, 118, 121]
123 Ops.INDEX dtypes.f32 [122, 18]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.AFTER dtypes.f32 [23, 106]
126 Ops.SHL dtypes.i32 [121, 25]
127 Ops.ADD dtypes.i32 [29, 126]
128 Ops.SHRINK dtypes.f32 [125, 127, 9]
129 Ops.LOAD dtypes.f32 [128]
130 Ops.INDEX dtypes.f32 [129, 18]
131 Ops.ADD dtypes.f32 [124, 130]
132 Ops.STORE dtypes.void [123, 131]
133 Ops.INDEX dtypes.f32 [122, 21]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.INDEX dtypes.f32 [129, 21]
136 Ops.ADD dtypes.f32 [134, 135]
137 Ops.STORE dtypes.void [133, 136]
138 Ops.INDEX dtypes.f32 [122, 25]
139 Ops.LOAD dtypes.f32 [138]
140 Ops.INDEX dtypes.f32 [129, 25]
141 Ops.ADD dtypes.f32 [139, 140]
142 Ops.STORE dtypes.void [138, 141]
143 Ops.INDEX dtypes.f32 [122, 41]
144 Ops.LOAD dtypes.f32 [143]
145 Ops.INDEX dtypes.f32 [129, 41]
146 Ops.ADD dtypes.f32 [144, 145]
147 Ops.STORE dtypes.void [143, 146]
148 Ops.AFTER dtypes.void [0, 132, 137, 142, 147]
149 Ops.END dtypes.void [148, 121]
150 Ops.AFTER dtypes.f32 [16, 149]
151 Ops.INDEX dtypes.f32 [150, 18]
152 Ops.LOAD dtypes.f32 [151]
153 Ops.CMPLT dtypes.bool [15, 152]
154 Ops.WHERE dtypes.f32 [153, 152, 15]
155 Ops.STORE dtypes.void [13, 154]
156 Ops.ADD dtypes.i32 [12, 9]
157 Ops.INDEX dtypes.f32 [6, 156]
158 Ops.INDEX dtypes.f32 [150, 21]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.CMPLT dtypes.bool [15, 159]
161 Ops.WHERE dtypes.f32 [160, 159, 15]
162 Ops.STORE dtypes.void [157, 161]
163 Ops.ADD dtypes.i32 [12, 4]
164 Ops.INDEX dtypes.f32 [6, 163]
165 Ops.INDEX dtypes.f32 [150, 25]
166 Ops.LOAD dtypes.f32 [165]
167 Ops.CMPLT dtypes.bool [15, 166]
168 Ops.WHERE dtypes.f32 [167, 166, 15]
169 Ops.STORE dtypes.void [164, 168]
170 Ops.ADD dtypes.i32 [12, 85]
171 Ops.INDEX dtypes.f32 [6, 170]
172 Ops.INDEX dtypes.f32 [150, 41]
173 Ops.LOAD dtypes.f32 [172]
174 Ops.CMPLT dtypes.bool [15, 173]
175 Ops.WHERE dtypes.f32 [174, 173, 15]
176 Ops.STORE dtypes.void [171, 175]
177 Ops.AFTER dtypes.void [0, 155, 162, 169, 176]
178 Ops.END dtypes.void [177, 109]
179 Ops.AFTER dtypes.void [0, 178, 178, 178, 178]
180 Ops.SINK dtypes.void [179] KernelInfo(name="r_8_8_4_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
181 Ops.SINK dtypes.void [179] KernelInfo(name="r_8_8_4_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=43520, lds=122880, mem=66560), optimized=True)
182 Ops.LINEAR dtypes.void [1, 2, 49, 54, 55, 8, 16, 32, 23, 0, 3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 17, 18, 20, 21, 24, 25, 33, 34, 36, 38, 40, 41, 42, 44, 45, 56, 57, 58, 59, 60, 84, 85, 35, 37, 39, 43, 46, 50, 51, 52, 53, 61, 62, 63, 64, 65, 47, 48, 66, 70, 71, 72, 69, 73, 77, 78, 79, 76, 80, 86, 87, 88, 83, 89, 67, 74, 81, 90, 68, 75, 82, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 6, 13, 19, 22, 26, 27, 28, 29, 30, 31, 103, 104, 105, 106, 107, 108, 125, 156, 157, 163, 164, 170, 171, 109, 110, 111, 113, 115, 117, 119, 120, 112, 114, 116, 118, 121, 122, 123, 124, 126, 127, 128, 129, 133, 134, 138, 139, 143, 144, 130, 131, 135, 136, 140, 141, 145, 146, 132, 137, 142, 147, 148, 149, 150, 151, 152, 158, 159, 165, 166, 172, 173, 153, 154, 160, 161, 167, 168, 174, 175, 155, 162, 169, 176, 177, 178, 179, 181]
183 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) r_8_8_4_4_16(float* data0_128, float* data1_128, float* data2_16384) {\n  float buf0[4];\n  float buf1[4];\n  __attribute__((shared, aligned(16)))float buf2[128];\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int alu0 = ((gidx0<<4)+lidx1);\n  *(buf1+0) = 0.0f;\n  *(buf1+1) = 0.0f;\n  *(buf1+2) = 0.0f;\n  *(buf1+3) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    float val0 = (*(data1_128+((Lidx0<<3)+lidx0)));\n    int alu5 = (alu0+((lidx0<<7)+(Lidx0<<10)));\n    float val1 = (*(data2_16384+alu5));\n    float val2 = (*(data2_16384+(alu5+4)));\n    float val3 = (*(data2_16384+(alu5+8)));\n    float val4 = (*(data2_16384+(alu5+12)));\n    *(buf1+0) = __builtin_fmaf(val0,val1,(*(buf1+0)));\n    *(buf1+1) = __builtin_fmaf(val0,val2,(*(buf1+1)));\n    *(buf1+2) = __builtin_fmaf(val0,val3,(*(buf1+2)));\n    *(buf1+3) = __builtin_fmaf(val0,val4,(*(buf1+3)));\n  }\n  int alu11 = ((lidx0==0)?1:0);\n  int alu12 = (lidx1<<5);\n  *((float4*)((buf2+((lidx0<<2)+alu12)))) = make_float4((*(buf1+0)),(*(buf1+1)),(*(buf1+2)),(*(buf1+3)));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  for (int Lidx103 = 0; Lidx103 < alu11; Lidx103++) {\n    *(buf0+0) = 0.0f;\n    *(buf0+1) = 0.0f;\n    *(buf0+2) = 0.0f;\n    *(buf0+3) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 8; Lidx102++) {\n      float4 val5 = (*((float4*)((buf2+(alu12+(Lidx102<<2))))));\n      *(buf0+0) = ((*(buf0+0))+val5.x);\n      *(buf0+1) = ((*(buf0+1))+val5.y);\n      *(buf0+2) = ((*(buf0+2))+val5.z);\n      *(buf0+3) = ((*(buf0+3))+val5.w);\n    }\n    float val6 = (*(buf0+0));\n    float val7 = (*(buf0+1));\n    float val8 = (*(buf0+2));\n    float val9 = (*(buf0+3));\n    float alu24 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val6)?val6:0.0f);\n    float alu25 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val7)?val7:0.0f);\n    float alu26 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val8)?val8:0.0f);\n    float alu27 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val9)?val9:0.0f);\n    *(data0_128+alu0) = alu24;\n    *(data0_128+(alu0+4)) = alu25;\n    *(data0_128+(alu0+8)) = alu26;\n    *(data0_128+(alu0+12)) = alu27;\n  }\n}"
184 Ops.PROGRAM dtypes.void [181, 182, 183] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 4, 1), params=(%2, %49, %55), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
185 Ops.SINK dtypes.void [180, 184]

