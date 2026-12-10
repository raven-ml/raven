# tolk D25 D89 golden=08ff0ad4ee583c142154f305a7ffbdbb
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.ALLOC dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 4
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CONST dtypes.weakint [] 32
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.RANGE dtypes.i32 [17] (AxisType.WEAK, 102)
19 Ops.AFTER dtypes.i32 [15, 18]
20 Ops.RANGE dtypes.i32 [19] (AxisType.WEAK, 103)
21 Ops.AFTER dtypes.f32 [6, 13, 20, 18]
22 Ops.INDEX dtypes.f32 [21, 9]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.CONST dtypes.weakint [] 128
25 Ops.ALLOC dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
26 Ops.SPECIAL dtypes.i32 [15] "lidx1"
27 Ops.CONST dtypes.weakint [] 5
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.SHL dtypes.i32 [26, 28]
30 Ops.SPECIAL dtypes.i32 [17] "lidx0"
31 Ops.ADD dtypes.i32 [29, 30]
32 Ops.INDEX dtypes.f32 [25, 31]
33 Ops.CONST dtypes.weakint [] 163840
34 Ops.PARAM dtypes.f32 [33] ParamArg(slot=1, dtype=dtypes.f32)
35 Ops.CONST dtypes.weakint [] 2560
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.MUL dtypes.i32 [3, 36]
38 Ops.ADD dtypes.i32 [31, 37]
39 Ops.CONST dtypes.weakint [] 2432
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [38, 40]
42 Ops.INDEX dtypes.f32 [34, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
45 Ops.INDEX dtypes.f32 [44, 3]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.SUB dtypes.f32 [43, 46]
48 Ops.CONST dtypes.weakint [] 2304
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.ADD dtypes.i32 [38, 49]
51 Ops.INDEX dtypes.f32 [34, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.SUB dtypes.f32 [52, 46]
54 Ops.CONST dtypes.weakint [] 2176
55 Ops.CAST dtypes.i32 [54] dtypes.i32
56 Ops.ADD dtypes.i32 [38, 55]
57 Ops.INDEX dtypes.f32 [34, 56]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.SUB dtypes.f32 [58, 46]
60 Ops.CONST dtypes.weakint [] 2048
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.ADD dtypes.i32 [38, 61]
63 Ops.INDEX dtypes.f32 [34, 62]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.SUB dtypes.f32 [64, 46]
66 Ops.CONST dtypes.weakint [] 1920
67 Ops.CAST dtypes.i32 [66] dtypes.i32
68 Ops.ADD dtypes.i32 [38, 67]
69 Ops.INDEX dtypes.f32 [34, 68]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.SUB dtypes.f32 [70, 46]
72 Ops.CONST dtypes.weakint [] 1792
73 Ops.CAST dtypes.i32 [72] dtypes.i32
74 Ops.ADD dtypes.i32 [38, 73]
75 Ops.INDEX dtypes.f32 [34, 74]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.SUB dtypes.f32 [76, 46]
78 Ops.CONST dtypes.weakint [] 1664
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.ADD dtypes.i32 [38, 79]
81 Ops.INDEX dtypes.f32 [34, 80]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.SUB dtypes.f32 [82, 46]
84 Ops.CONST dtypes.weakint [] 1536
85 Ops.CAST dtypes.i32 [84] dtypes.i32
86 Ops.ADD dtypes.i32 [38, 85]
87 Ops.INDEX dtypes.f32 [34, 86]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.SUB dtypes.f32 [88, 46]
90 Ops.CONST dtypes.weakint [] 1408
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.ADD dtypes.i32 [38, 91]
93 Ops.INDEX dtypes.f32 [34, 92]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.SUB dtypes.f32 [94, 46]
96 Ops.CONST dtypes.weakint [] 1280
97 Ops.CAST dtypes.i32 [96] dtypes.i32
98 Ops.ADD dtypes.i32 [38, 97]
99 Ops.INDEX dtypes.f32 [34, 98]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.SUB dtypes.f32 [100, 46]
102 Ops.CONST dtypes.weakint [] 1152
103 Ops.CAST dtypes.i32 [102] dtypes.i32
104 Ops.ADD dtypes.i32 [38, 103]
105 Ops.INDEX dtypes.f32 [34, 104]
106 Ops.LOAD dtypes.f32 [105]
107 Ops.SUB dtypes.f32 [106, 46]
108 Ops.CONST dtypes.weakint [] 1024
109 Ops.CAST dtypes.i32 [108] dtypes.i32
110 Ops.ADD dtypes.i32 [38, 109]
111 Ops.INDEX dtypes.f32 [34, 110]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.SUB dtypes.f32 [112, 46]
114 Ops.CONST dtypes.weakint [] 896
115 Ops.CAST dtypes.i32 [114] dtypes.i32
116 Ops.ADD dtypes.i32 [38, 115]
117 Ops.INDEX dtypes.f32 [34, 116]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.SUB dtypes.f32 [118, 46]
120 Ops.CONST dtypes.weakint [] 768
121 Ops.CAST dtypes.i32 [120] dtypes.i32
122 Ops.ADD dtypes.i32 [38, 121]
123 Ops.INDEX dtypes.f32 [34, 122]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.SUB dtypes.f32 [124, 46]
126 Ops.CONST dtypes.weakint [] 640
127 Ops.CAST dtypes.i32 [126] dtypes.i32
128 Ops.ADD dtypes.i32 [38, 127]
129 Ops.INDEX dtypes.f32 [34, 128]
130 Ops.LOAD dtypes.f32 [129]
131 Ops.SUB dtypes.f32 [130, 46]
132 Ops.CONST dtypes.weakint [] 512
133 Ops.CAST dtypes.i32 [132] dtypes.i32
134 Ops.ADD dtypes.i32 [38, 133]
135 Ops.INDEX dtypes.f32 [34, 134]
136 Ops.LOAD dtypes.f32 [135]
137 Ops.SUB dtypes.f32 [136, 46]
138 Ops.CONST dtypes.weakint [] 384
139 Ops.CAST dtypes.i32 [138] dtypes.i32
140 Ops.ADD dtypes.i32 [38, 139]
141 Ops.INDEX dtypes.f32 [34, 140]
142 Ops.LOAD dtypes.f32 [141]
143 Ops.SUB dtypes.f32 [142, 46]
144 Ops.CONST dtypes.weakint [] 256
145 Ops.CAST dtypes.i32 [144] dtypes.i32
146 Ops.ADD dtypes.i32 [38, 145]
147 Ops.INDEX dtypes.f32 [34, 146]
148 Ops.LOAD dtypes.f32 [147]
149 Ops.SUB dtypes.f32 [148, 46]
150 Ops.CAST dtypes.i32 [24] dtypes.i32
151 Ops.ADD dtypes.i32 [38, 150]
152 Ops.INDEX dtypes.f32 [34, 151]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.SUB dtypes.f32 [153, 46]
155 Ops.INDEX dtypes.f32 [34, 38]
156 Ops.LOAD dtypes.f32 [155]
157 Ops.SUB dtypes.f32 [156, 46]
158 Ops.MUL dtypes.f32 [157, 157]
159 Ops.MULACC dtypes.f32 [154, 154, 158]
160 Ops.MULACC dtypes.f32 [149, 149, 159]
161 Ops.MULACC dtypes.f32 [143, 143, 160]
162 Ops.MULACC dtypes.f32 [137, 137, 161]
163 Ops.MULACC dtypes.f32 [131, 131, 162]
164 Ops.MULACC dtypes.f32 [125, 125, 163]
165 Ops.MULACC dtypes.f32 [119, 119, 164]
166 Ops.MULACC dtypes.f32 [113, 113, 165]
167 Ops.MULACC dtypes.f32 [107, 107, 166]
168 Ops.MULACC dtypes.f32 [101, 101, 167]
169 Ops.MULACC dtypes.f32 [95, 95, 168]
170 Ops.MULACC dtypes.f32 [89, 89, 169]
171 Ops.MULACC dtypes.f32 [83, 83, 170]
172 Ops.MULACC dtypes.f32 [77, 77, 171]
173 Ops.MULACC dtypes.f32 [71, 71, 172]
174 Ops.MULACC dtypes.f32 [65, 65, 173]
175 Ops.MULACC dtypes.f32 [59, 59, 174]
176 Ops.MULACC dtypes.f32 [53, 53, 175]
177 Ops.MULACC dtypes.f32 [47, 47, 176]
178 Ops.STORE dtypes.void [32, 177]
179 Ops.BARRIER dtypes.void [178]
180 Ops.AFTER dtypes.f32 [25, 179]
181 Ops.SHL dtypes.i32 [20, 28]
182 Ops.ADD dtypes.i32 [181, 18]
183 Ops.INDEX dtypes.f32 [180, 182]
184 Ops.LOAD dtypes.f32 [183]
185 Ops.ADD dtypes.f32 [23, 184]
186 Ops.STORE dtypes.void [22, 185]
187 Ops.END dtypes.void [186, 20]
188 Ops.END dtypes.void [187, 18]
189 Ops.AFTER dtypes.f32 [6, 188]
190 Ops.INDEX dtypes.f32 [189, 9]
191 Ops.LOAD dtypes.f32 [190]
192 Ops.CONST dtypes.weakfloat [] 0.0003906250058207661
193 Ops.CAST dtypes.f32 [192] dtypes.f32
194 Ops.MUL dtypes.f32 [191, 193]
195 Ops.CONST dtypes.weakfloat [] 9.999999747378752e-06
196 Ops.CAST dtypes.f32 [195] dtypes.f32
197 Ops.ADD dtypes.f32 [194, 196]
198 Ops.SQRT dtypes.f32 [197]
199 Ops.RECIP dtypes.f32 [198]
200 Ops.CMPEQ dtypes.bool [30, 9]
201 Ops.CMPEQ dtypes.bool [26, 9]
202 Ops.AND dtypes.bool [200, 201]
203 Ops.STORE dtypes.void [4, 199, 202]
204 Ops.SINK dtypes.void [203] KernelInfo(name="r_64_32_4_20", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(20, AxisType.UPCAST))), optimized=True)
205 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
206 Ops.AFTER dtypes.f32 [205, 3]
207 Ops.INDEX dtypes.f32 [206, 9]
208 Ops.STORE dtypes.void [207, 12]
209 Ops.AFTER dtypes.f32 [205, 208, 20, 18]
210 Ops.INDEX dtypes.f32 [209, 9]
211 Ops.LOAD dtypes.f32 [210]
212 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
213 Ops.INDEX dtypes.f32 [212, 31]
214 Ops.STORE dtypes.void [213, 177]
215 Ops.BARRIER dtypes.void [214]
216 Ops.AFTER dtypes.f32 [212, 215]
217 Ops.INDEX dtypes.f32 [216, 182]
218 Ops.LOAD dtypes.f32 [217]
219 Ops.ADD dtypes.f32 [211, 218]
220 Ops.STORE dtypes.void [210, 219]
221 Ops.END dtypes.void [220, 20]
222 Ops.END dtypes.void [221, 18]
223 Ops.AFTER dtypes.f32 [205, 222]
224 Ops.INDEX dtypes.f32 [223, 9]
225 Ops.LOAD dtypes.f32 [224]
226 Ops.MUL dtypes.f32 [225, 193]
227 Ops.ADD dtypes.f32 [226, 196]
228 Ops.SQRT dtypes.f32 [227]
229 Ops.RECIP dtypes.f32 [228]
230 Ops.STORE dtypes.void [4, 229]
231 Ops.SINK dtypes.void [230] KernelInfo(name="r_64_32_4_20", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(20, AxisType.UPCAST))), estimates=Estimates(ops=1589248, lds=4947968, mem=655872), optimized=True)
232 Ops.IF dtypes.void [202, 4]
233 Ops.ENDIF dtypes.void [232]
234 Ops.LINEAR dtypes.void [0, 1, 33, 34, 44, 5, 205, 24, 212, 2, 3, 16, 17, 30, 14, 15, 26, 108, 109, 35, 36, 27, 28, 29, 31, 37, 38, 110, 111, 112, 102, 103, 104, 105, 106, 150, 151, 152, 153, 96, 97, 98, 99, 100, 90, 91, 92, 93, 94, 84, 85, 86, 87, 88, 78, 79, 80, 81, 82, 72, 73, 74, 75, 76, 66, 67, 68, 69, 70, 60, 61, 62, 63, 64, 54, 55, 56, 57, 58, 48, 49, 50, 51, 52, 39, 40, 41, 42, 43, 144, 145, 146, 147, 148, 138, 139, 140, 141, 142, 132, 133, 134, 135, 136, 126, 127, 128, 129, 130, 120, 121, 122, 123, 124, 114, 115, 116, 117, 118, 155, 156, 45, 46, 206, 213, 157, 158, 113, 107, 154, 101, 95, 89, 83, 77, 71, 65, 59, 53, 47, 149, 143, 137, 131, 125, 119, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 214, 215, 216, 8, 9, 207, 11, 12, 208, 18, 19, 20, 209, 210, 211, 181, 182, 217, 218, 219, 220, 221, 222, 223, 224, 225, 4, 192, 193, 195, 196, 226, 227, 228, 229, 200, 201, 202, 232, 230, 233, 231]
235 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, const)) float __ocml_sqrt_f32(float);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 128))) r_64_32_4_20(float* data0_64, float* data1_163840, float* data2_64) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[128];\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int alu0 = ((lidx1<<5)+lidx0);\n  int alu1 = (alu0+(gidx0*2560));\n  float val0 = (*(data1_163840+(alu1+1024)));\n  float val1 = (*(data1_163840+(alu1+1152)));\n  float val2 = (*(data1_163840+(alu1+128)));\n  float val3 = (*(data1_163840+(alu1+1280)));\n  float val4 = (*(data1_163840+(alu1+1408)));\n  float val5 = (*(data1_163840+(alu1+1536)));\n  float val6 = (*(data1_163840+(alu1+1664)));\n  float val7 = (*(data1_163840+(alu1+1792)));\n  float val8 = (*(data1_163840+(alu1+1920)));\n  float val9 = (*(data1_163840+(alu1+2048)));\n  float val10 = (*(data1_163840+(alu1+2176)));\n  float val11 = (*(data1_163840+(alu1+2304)));\n  float val12 = (*(data1_163840+(alu1+2432)));\n  float val13 = (*(data1_163840+(alu1+256)));\n  float val14 = (*(data1_163840+(alu1+384)));\n  float val15 = (*(data1_163840+(alu1+512)));\n  float val16 = (*(data1_163840+(alu1+640)));\n  float val17 = (*(data1_163840+(alu1+768)));\n  float val18 = (*(data1_163840+(alu1+896)));\n  float val19 = (*(data1_163840+alu1));\n  float val20 = (*(data2_64+gidx0));\n  float alu2 = (val19-val20);\n  float alu3 = (val0-val20);\n  float alu4 = (val1-val20);\n  float alu5 = (val2-val20);\n  float alu6 = (val3-val20);\n  float alu7 = (val4-val20);\n  float alu8 = (val5-val20);\n  float alu9 = (val6-val20);\n  float alu10 = (val7-val20);\n  float alu11 = (val8-val20);\n  float alu12 = (val9-val20);\n  float alu13 = (val10-val20);\n  float alu14 = (val11-val20);\n  float alu15 = (val12-val20);\n  float alu16 = (val13-val20);\n  float alu17 = (val14-val20);\n  float alu18 = (val15-val20);\n  float alu19 = (val16-val20);\n  float alu20 = (val17-val20);\n  float alu21 = (val18-val20);\n  *(buf1+alu0) = __builtin_fmaf(alu15,alu15,__builtin_fmaf(alu14,alu14,__builtin_fmaf(alu13,alu13,__builtin_fmaf(alu12,alu12,__builtin_fmaf(alu11,alu11,__builtin_fmaf(alu10,alu10,__builtin_fmaf(alu9,alu9,__builtin_fmaf(alu8,alu8,__builtin_fmaf(alu7,alu7,__builtin_fmaf(alu6,alu6,__builtin_fmaf(alu4,alu4,__builtin_fmaf(alu3,alu3,__builtin_fmaf(alu21,alu21,__builtin_fmaf(alu20,alu20,__builtin_fmaf(alu19,alu19,__builtin_fmaf(alu18,alu18,__builtin_fmaf(alu17,alu17,__builtin_fmaf(alu16,alu16,__builtin_fmaf(alu5,alu5,(alu2*alu2))))))))))))))))))));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 32; Lidx102++) {\n    for (int Lidx103 = 0; Lidx103 < 4; Lidx103++) {\n      float val21 = (*(buf1+((Lidx103<<5)+Lidx102)));\n      *(buf0+0) = ((*(buf0+0))+val21);\n    }\n  }\n  if (((lidx0==0)&(lidx1==0))) {\n    *(data0_64+gidx0) = (1/__ocml_sqrt_f32((((*(buf0+0))*0.0003906250058207661f)+9.999999747378752e-06f)));\n  }\n}"
236 Ops.PROGRAM dtypes.void [231, 234, 235] ProgramInfo(global_size=(64, 1, 1), local_size=(32, 4, 1), params=(%1, %34, %44), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
237 Ops.SINK dtypes.void [204, 236]

