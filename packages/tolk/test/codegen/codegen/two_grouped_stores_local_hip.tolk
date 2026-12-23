# tolk D89 D738 golden=c73090a7ebcb598d09c6bb9e5e034dfa
0 Ops.CONST dtypes.weakint [] 1024
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 4
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.SPECIAL dtypes.i32 [6] "lidx1"
9 Ops.SHL dtypes.i32 [8, 3]
10 Ops.ADD dtypes.i32 [7, 9]
11 Ops.SPECIAL dtypes.i32 [6] "lidx0"
12 Ops.ADD dtypes.i32 [10, 11]
13 Ops.CONST dtypes.weakint [] 32
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SPECIAL dtypes.i32 [14] "gidx1"
16 Ops.CONST dtypes.weakint [] 5
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.SHL dtypes.i32 [15, 17]
19 Ops.ADD dtypes.i32 [12, 18]
20 Ops.INDEX dtypes.f32 [1, 19]
21 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
22 Ops.INDEX dtypes.f32 [21, 19]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.CONST dtypes.weakint [] 1
25 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=6, dtype=dtypes.f32, addrspace=AddrSpace.REG)
26 Ops.STACK dtypes.void []
27 Ops.AFTER dtypes.f32 [25, 15]
28 Ops.CONST dtypes.weakint [] 0
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.f32 [27, 29]
31 Ops.CONST dtypes.weakfloat [] -inf
32 Ops.CAST dtypes.f32 [31] dtypes.f32
33 Ops.STORE dtypes.void [30, 32]
34 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=9, dtype=dtypes.f32, addrspace=AddrSpace.REG)
35 Ops.AFTER dtypes.f32 [34, 11, 15]
36 Ops.INDEX dtypes.f32 [35, 29]
37 Ops.CONST dtypes.weakfloat [] 0.0
38 Ops.CAST dtypes.f32 [37] dtypes.f32
39 Ops.STORE dtypes.void [36, 38]
40 Ops.CONST dtypes.weakint [] 8
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=10, dtype=dtypes.f32, addrspace=AddrSpace.REG)
43 Ops.AFTER dtypes.f32 [42, 15]
44 Ops.INDEX dtypes.f32 [43, 29]
45 Ops.STORE dtypes.void [44, 32]
46 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=11, dtype=dtypes.f32, addrspace=AddrSpace.REG)
47 Ops.AFTER dtypes.f32 [46, 8, 11, 15]
48 Ops.INDEX dtypes.f32 [47, 29]
49 Ops.STORE dtypes.void [48, 32]
50 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.REG)
51 Ops.AFTER dtypes.f32 [50, 11, 15]
52 Ops.INDEX dtypes.f32 [51, 29]
53 Ops.STORE dtypes.void [52, 32]
54 Ops.RANGE dtypes.i32 [41] (AxisType.WEAK, 0)
55 Ops.AFTER dtypes.f32 [50, 53, 54]
56 Ops.INDEX dtypes.f32 [55, 29]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.SHL dtypes.i32 [54, 3]
59 Ops.ADD dtypes.i32 [58, 11]
60 Ops.ADD dtypes.i32 [59, 18]
61 Ops.INDEX dtypes.f32 [21, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.CMPLT dtypes.bool [57, 62]
64 Ops.WHERE dtypes.f32 [63, 62, 57]
65 Ops.STORE dtypes.void [56, 64]
66 Ops.END dtypes.void [65, 54]
67 Ops.AFTER dtypes.i32 [3, 66]
68 Ops.RANGE dtypes.i32 [67] (AxisType.WEAK, 1)
69 Ops.AFTER dtypes.f32 [46, 49, 68]
70 Ops.INDEX dtypes.f32 [69, 29]
71 Ops.LOAD dtypes.f32 [70]
72 Ops.SHL dtypes.i32 [68, 6]
73 Ops.ADD dtypes.i32 [9, 72]
74 Ops.ADD dtypes.i32 [73, 11]
75 Ops.ADD dtypes.i32 [74, 18]
76 Ops.INDEX dtypes.f32 [21, 75]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.CMPLT dtypes.bool [71, 77]
79 Ops.WHERE dtypes.f32 [78, 77, 71]
80 Ops.STORE dtypes.void [70, 79]
81 Ops.END dtypes.void [80, 68]
82 Ops.AFTER dtypes.i32 [6, 81]
83 Ops.RANGE dtypes.i32 [82] (AxisType.WEAK, 105, -1)
84 Ops.AFTER dtypes.i32 [6, 83]
85 Ops.RANGE dtypes.i32 [84] (AxisType.WEAK, 106)
86 Ops.AFTER dtypes.f32 [42, 45, 85, 83]
87 Ops.INDEX dtypes.f32 [86, 29]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.CONST dtypes.weakint [] 16
90 Ops.BUFFER dtypes.f32 [89] ParamArg(slot=13, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
91 Ops.ADD dtypes.i32 [9, 11]
92 Ops.INDEX dtypes.f32 [90, 91]
93 Ops.AFTER dtypes.f32 [46, 81]
94 Ops.INDEX dtypes.f32 [93, 29]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.STORE dtypes.void [92, 95]
97 Ops.BARRIER dtypes.void [96]
98 Ops.AFTER dtypes.f32 [90, 97]
99 Ops.SHL dtypes.i32 [85, 3]
100 Ops.ADD dtypes.i32 [99, 83]
101 Ops.INDEX dtypes.f32 [98, 100]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.CMPLT dtypes.bool [88, 102]
104 Ops.WHERE dtypes.f32 [103, 102, 88]
105 Ops.STORE dtypes.void [87, 104]
106 Ops.END dtypes.void [105, 85]
107 Ops.END dtypes.void [106, 83]
108 Ops.AFTER dtypes.i32 [41, 107]
109 Ops.RANGE dtypes.i32 [108] (AxisType.WEAK, 2)
110 Ops.AFTER dtypes.f32 [34, 39, 109]
111 Ops.INDEX dtypes.f32 [110, 29]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.SHL dtypes.i32 [109, 3]
114 Ops.ADD dtypes.i32 [113, 11]
115 Ops.ADD dtypes.i32 [114, 18]
116 Ops.INDEX dtypes.f32 [21, 115]
117 Ops.LOAD dtypes.f32 [116]
118 Ops.AFTER dtypes.f32 [42, 107]
119 Ops.INDEX dtypes.f32 [118, 29]
120 Ops.LOAD dtypes.f32 [119]
121 Ops.SUB dtypes.f32 [117, 120]
122 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
123 Ops.CAST dtypes.f32 [122] dtypes.f32
124 Ops.MUL dtypes.f32 [121, 123]
125 Ops.EXP2 dtypes.f32 [124]
126 Ops.ADD dtypes.f32 [112, 125]
127 Ops.STORE dtypes.void [111, 126]
128 Ops.END dtypes.void [127, 109]
129 Ops.AFTER dtypes.i32 [6, 128]
130 Ops.RANGE dtypes.i32 [129] (AxisType.WEAK, 105)
131 Ops.AFTER dtypes.f32 [25, 33, 130]
132 Ops.INDEX dtypes.f32 [131, 29]
133 Ops.LOAD dtypes.f32 [132]
134 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=17, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
135 Ops.INDEX dtypes.f32 [134, 11]
136 Ops.AFTER dtypes.f32 [50, 66]
137 Ops.INDEX dtypes.f32 [136, 29]
138 Ops.LOAD dtypes.f32 [137]
139 Ops.STORE dtypes.void [135, 138]
140 Ops.BARRIER dtypes.void [139]
141 Ops.AFTER dtypes.f32 [134, 140]
142 Ops.INDEX dtypes.f32 [141, 130]
143 Ops.LOAD dtypes.f32 [142]
144 Ops.CMPLT dtypes.bool [133, 143]
145 Ops.WHERE dtypes.f32 [144, 143, 133]
146 Ops.STORE dtypes.void [132, 145]
147 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=8, dtype=dtypes.f32, addrspace=AddrSpace.REG)
148 Ops.AFTER dtypes.f32 [147, 15]
149 Ops.INDEX dtypes.f32 [148, 29]
150 Ops.STORE dtypes.void [149, 38]
151 Ops.AFTER dtypes.f32 [147, 150, 130]
152 Ops.INDEX dtypes.f32 [151, 29]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=15, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
155 Ops.INDEX dtypes.f32 [154, 11]
156 Ops.AFTER dtypes.f32 [34, 128]
157 Ops.INDEX dtypes.f32 [156, 29]
158 Ops.LOAD dtypes.f32 [157]
159 Ops.STORE dtypes.void [155, 158]
160 Ops.BARRIER dtypes.void [159]
161 Ops.AFTER dtypes.f32 [154, 160]
162 Ops.INDEX dtypes.f32 [161, 130]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.ADD dtypes.f32 [153, 163]
165 Ops.STORE dtypes.void [152, 164]
166 Ops.AFTER dtypes.void [26, 146, 165]
167 Ops.END dtypes.void [166, 130]
168 Ops.AFTER dtypes.f32 [25, 167]
169 Ops.INDEX dtypes.f32 [168, 29]
170 Ops.LOAD dtypes.f32 [169]
171 Ops.SUB dtypes.f32 [23, 170]
172 Ops.MUL dtypes.f32 [171, 123]
173 Ops.EXP2 dtypes.f32 [172]
174 Ops.AFTER dtypes.f32 [147, 167]
175 Ops.INDEX dtypes.f32 [174, 29]
176 Ops.LOAD dtypes.f32 [175]
177 Ops.RECIP dtypes.f32 [176]
178 Ops.MUL dtypes.f32 [173, 177]
179 Ops.STORE dtypes.void [20, 178]
180 Ops.SINK dtypes.void [179] KernelInfo(name="r_32_2_4_4_8_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL))), optimized=True)
181 Ops.SINK dtypes.void [179] KernelInfo(name="r_32_2_4_4_8_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=48128, lds=88064, mem=8192), optimized=True)
182 Ops.LINEAR dtypes.void [0, 1, 21, 24, 25, 34, 42, 46, 50, 147, 89, 90, 5, 134, 154, 2, 3, 6, 11, 13, 14, 15, 16, 17, 18, 28, 29, 31, 32, 40, 41, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 8, 9, 47, 48, 67, 49, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 93, 94, 95, 43, 44, 82, 91, 92, 96, 97, 98, 45, 83, 84, 85, 86, 87, 88, 99, 100, 101, 102, 103, 104, 105, 106, 107, 118, 119, 120, 35, 36, 37, 38, 108, 122, 123, 39, 109, 110, 111, 112, 113, 114, 115, 116, 117, 121, 124, 125, 126, 127, 128, 136, 137, 138, 156, 157, 158, 26, 27, 30, 129, 135, 139, 140, 141, 148, 149, 155, 159, 160, 161, 33, 150, 130, 131, 132, 133, 142, 143, 151, 152, 153, 162, 163, 144, 145, 164, 146, 165, 166, 167, 4, 7, 10, 12, 19, 22, 23, 168, 169, 170, 174, 175, 176, 20, 171, 172, 173, 177, 178, 179, 181]
183 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, pure)) float __ocml_exp2_f32(float);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_32_2_4_4_8_2_8(float* data0_1024, float* data1_1024) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  float buf3[1];\n  float buf4[1];\n  float buf5[1];\n  __attribute__((shared, aligned(16)))float buf6[16];\n  __attribute__((shared, aligned(16)))float buf7[4];\n  __attribute__((shared, aligned(16)))float buf8[4];\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int gidx1 = __ockl_get_group_id(1); /* 32 */\n  int alu0 = (gidx1<<5);\n  *(buf4+0) = ((float)(-INFINITY));\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    float val0 = (*(buf4+0));\n    float val1 = (*(data1_1024+((Lidx0<<2)+lidx0+alu0)));\n    float alu2 = ((val0<val1)?val1:val0);\n    *(buf4+0) = alu2;\n  }\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int alu5 = (lidx1<<2);\n  *(buf3+0) = ((float)(-INFINITY));\n  for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {\n    float val2 = (*(buf3+0));\n    float val3 = (*(data1_1024+(alu5+(Lidx1<<4)+lidx0+alu0)));\n    float alu7 = ((val2<val3)?val3:val2);\n    *(buf3+0) = alu7;\n  }\n  *(buf6+(alu5+lidx0)) = (*(buf3+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf2+0) = ((float)(-INFINITY));\n  for (int Lidx105_m1 = 0; Lidx105_m1 < 4; Lidx105_m1++) {\n    for (int Lidx106 = 0; Lidx106 < 4; Lidx106++) {\n      float val4 = (*(buf2+0));\n      float val5 = (*(buf6+((Lidx106<<2)+Lidx105_m1)));\n      float alu13 = ((val4<val5)?val5:val4);\n      *(buf2+0) = alu13;\n    }\n  }\n  *(buf1+0) = 0.0f;\n  for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {\n    float val6 = (*(data1_1024+((Lidx2<<2)+lidx0+alu0)));\n    *(buf1+0) = ((*(buf1+0))+__ocml_exp2_f32(((val6-(*(buf2+0)))*1.4426950216293335f)));\n  }\n  *(buf7+lidx0) = (*(buf4+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf8+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = ((float)(-INFINITY));\n  *(buf5+0) = 0.0f;\n  for (int Lidx105 = 0; Lidx105 < 4; Lidx105++) {\n    float val7 = (*(buf0+0));\n    float val8 = (*(buf7+Lidx105));\n    float val9 = (*(buf8+Lidx105));\n    float alu26 = ((val7<val8)?val8:val7);\n    *(buf0+0) = alu26;\n    *(buf5+0) = ((*(buf5+0))+val9);\n  }\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int alu30 = ((gidx0<<4)+alu5+lidx0+alu0);\n  float val10 = (*(data1_1024+alu30));\n  *(data0_1024+alu30) = (__ocml_exp2_f32(((val10-(*(buf0+0)))*1.4426950216293335f))*(1/(*(buf5+0))));\n}"
184 Ops.PROGRAM dtypes.void [181, 182, 183] ProgramInfo(global_size=(2, 32, 1), local_size=(4, 4, 1), params=(%1, %21), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
185 Ops.SINK dtypes.void [180, 184]

