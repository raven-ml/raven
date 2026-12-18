# tolk D89 golden=ca1c7529d8a4866a8ff7020d2573e87c
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 4096
2 Ops.PARAM dtypes.f16 [1] ParamArg(slot=0, dtype=dtypes.f16)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHR dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 6
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.SPECIAL dtypes.i32 [7] "gidx1"
13 Ops.CONST dtypes.weakint [] 10
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SHL dtypes.i32 [12, 14]
16 Ops.ADD dtypes.i32 [11, 15]
17 Ops.SPECIAL dtypes.i32 [7] "gidx0"
18 Ops.SHL dtypes.i32 [17, 7]
19 Ops.CONST dtypes.weakint [] 15
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.AND dtypes.i32 [5, 20]
22 Ops.ADD dtypes.i32 [18, 21]
23 Ops.ADD dtypes.i32 [16, 22]
24 Ops.INDEX dtypes.f16 [2, 23]
25 Ops.CONST dtypes.weakint [] 8
26 Ops.BUFFER dtypes.f32 [25] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
27 Ops.AFTER dtypes.f32 [26, 5, 12, 17]
28 Ops.CONST dtypes.weakint [] 0
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.f32 [27, 29]
31 Ops.CONST dtypes.weakfloat [] 0.0
32 Ops.CAST dtypes.f32 [31] dtypes.f32
33 Ops.STORE dtypes.void [30, 32]
34 Ops.CONST dtypes.weakint [] 1
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.INDEX dtypes.f32 [27, 35]
37 Ops.STORE dtypes.void [36, 32]
38 Ops.CONST dtypes.weakint [] 2
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.INDEX dtypes.f32 [27, 39]
41 Ops.STORE dtypes.void [40, 32]
42 Ops.CONST dtypes.weakint [] 3
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.INDEX dtypes.f32 [27, 43]
45 Ops.STORE dtypes.void [44, 32]
46 Ops.INDEX dtypes.f32 [27, 7]
47 Ops.STORE dtypes.void [46, 32]
48 Ops.CONST dtypes.weakint [] 5
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.INDEX dtypes.f32 [27, 49]
51 Ops.STORE dtypes.void [50, 32]
52 Ops.INDEX dtypes.f32 [27, 10]
53 Ops.STORE dtypes.void [52, 32]
54 Ops.CONST dtypes.weakint [] 7
55 Ops.CAST dtypes.i32 [54] dtypes.i32
56 Ops.INDEX dtypes.f32 [27, 55]
57 Ops.STORE dtypes.void [56, 32]
58 Ops.RANGE dtypes.i32 [7] (AxisType.WEAK, 0)
59 Ops.AFTER dtypes.f32 [26, 33, 37, 41, 45, 47, 51, 53, 57, 58]
60 Ops.INDEX dtypes.f32 [59, 29]
61 Ops.PARAM dtypes.f16 [1] ParamArg(slot=1, dtype=dtypes.f16)
62 Ops.SHL dtypes.i32 [21, 10]
63 Ops.ADD dtypes.i32 [62, 15]
64 Ops.SHL dtypes.i32 [58, 7]
65 Ops.ADD dtypes.i32 [63, 64]
66 Ops.SHRINK dtypes.f16 [61, 65, 7]
67 Ops.LOAD dtypes.f16 [66]
68 Ops.INDEX dtypes.f16 [67, 29]
69 Ops.INDEX dtypes.f16 [67, 35]
70 Ops.INDEX dtypes.f16 [67, 39]
71 Ops.INDEX dtypes.f16 [67, 43]
72 Ops.ADD dtypes.i32 [65, 7]
73 Ops.SHRINK dtypes.f16 [61, 72, 7]
74 Ops.LOAD dtypes.f16 [73]
75 Ops.INDEX dtypes.f16 [74, 29]
76 Ops.INDEX dtypes.f16 [74, 35]
77 Ops.INDEX dtypes.f16 [74, 39]
78 Ops.INDEX dtypes.f16 [74, 43]
79 Ops.CAST dtypes.i32 [25] dtypes.i32
80 Ops.ADD dtypes.i32 [65, 79]
81 Ops.SHRINK dtypes.f16 [61, 80, 7]
82 Ops.LOAD dtypes.f16 [81]
83 Ops.INDEX dtypes.f16 [82, 29]
84 Ops.INDEX dtypes.f16 [82, 35]
85 Ops.INDEX dtypes.f16 [82, 39]
86 Ops.INDEX dtypes.f16 [82, 43]
87 Ops.CONST dtypes.weakint [] 12
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.ADD dtypes.i32 [65, 88]
90 Ops.SHRINK dtypes.f16 [61, 89, 7]
91 Ops.LOAD dtypes.f16 [90]
92 Ops.INDEX dtypes.f16 [91, 29]
93 Ops.INDEX dtypes.f16 [91, 35]
94 Ops.INDEX dtypes.f16 [91, 39]
95 Ops.INDEX dtypes.f16 [91, 43]
96 Ops.STACK dtypes.f16 [68, 69, 70, 71, 75, 76, 77, 78, 83, 84, 85, 86, 92, 93, 94, 95]
97 Ops.PARAM dtypes.f16 [1] ParamArg(slot=2, dtype=dtypes.f16)
98 Ops.SHL dtypes.i32 [58, 14]
99 Ops.ADD dtypes.i32 [22, 98]
100 Ops.INDEX dtypes.f16 [97, 99]
101 Ops.LOAD dtypes.f16 [100]
102 Ops.CONST dtypes.weakint [] 64
103 Ops.CAST dtypes.i32 [102] dtypes.i32
104 Ops.ADD dtypes.i32 [99, 103]
105 Ops.INDEX dtypes.f16 [97, 104]
106 Ops.LOAD dtypes.f16 [105]
107 Ops.CONST dtypes.weakint [] 128
108 Ops.CAST dtypes.i32 [107] dtypes.i32
109 Ops.ADD dtypes.i32 [99, 108]
110 Ops.INDEX dtypes.f16 [97, 109]
111 Ops.LOAD dtypes.f16 [110]
112 Ops.CONST dtypes.weakint [] 192
113 Ops.CAST dtypes.i32 [112] dtypes.i32
114 Ops.ADD dtypes.i32 [99, 113]
115 Ops.INDEX dtypes.f16 [97, 114]
116 Ops.LOAD dtypes.f16 [115]
117 Ops.CONST dtypes.weakint [] 256
118 Ops.CAST dtypes.i32 [117] dtypes.i32
119 Ops.ADD dtypes.i32 [99, 118]
120 Ops.INDEX dtypes.f16 [97, 119]
121 Ops.LOAD dtypes.f16 [120]
122 Ops.CONST dtypes.weakint [] 320
123 Ops.CAST dtypes.i32 [122] dtypes.i32
124 Ops.ADD dtypes.i32 [99, 123]
125 Ops.INDEX dtypes.f16 [97, 124]
126 Ops.LOAD dtypes.f16 [125]
127 Ops.CONST dtypes.weakint [] 384
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.ADD dtypes.i32 [99, 128]
130 Ops.INDEX dtypes.f16 [97, 129]
131 Ops.LOAD dtypes.f16 [130]
132 Ops.CONST dtypes.weakint [] 448
133 Ops.CAST dtypes.i32 [132] dtypes.i32
134 Ops.ADD dtypes.i32 [99, 133]
135 Ops.INDEX dtypes.f16 [97, 134]
136 Ops.LOAD dtypes.f16 [135]
137 Ops.CONST dtypes.weakint [] 512
138 Ops.CAST dtypes.i32 [137] dtypes.i32
139 Ops.ADD dtypes.i32 [99, 138]
140 Ops.INDEX dtypes.f16 [97, 139]
141 Ops.LOAD dtypes.f16 [140]
142 Ops.CONST dtypes.weakint [] 576
143 Ops.CAST dtypes.i32 [142] dtypes.i32
144 Ops.ADD dtypes.i32 [99, 143]
145 Ops.INDEX dtypes.f16 [97, 144]
146 Ops.LOAD dtypes.f16 [145]
147 Ops.CONST dtypes.weakint [] 640
148 Ops.CAST dtypes.i32 [147] dtypes.i32
149 Ops.ADD dtypes.i32 [99, 148]
150 Ops.INDEX dtypes.f16 [97, 149]
151 Ops.LOAD dtypes.f16 [150]
152 Ops.CONST dtypes.weakint [] 704
153 Ops.CAST dtypes.i32 [152] dtypes.i32
154 Ops.ADD dtypes.i32 [99, 153]
155 Ops.INDEX dtypes.f16 [97, 154]
156 Ops.LOAD dtypes.f16 [155]
157 Ops.CONST dtypes.weakint [] 768
158 Ops.CAST dtypes.i32 [157] dtypes.i32
159 Ops.ADD dtypes.i32 [99, 158]
160 Ops.INDEX dtypes.f16 [97, 159]
161 Ops.LOAD dtypes.f16 [160]
162 Ops.CONST dtypes.weakint [] 832
163 Ops.CAST dtypes.i32 [162] dtypes.i32
164 Ops.ADD dtypes.i32 [99, 163]
165 Ops.INDEX dtypes.f16 [97, 164]
166 Ops.LOAD dtypes.f16 [165]
167 Ops.CONST dtypes.weakint [] 896
168 Ops.CAST dtypes.i32 [167] dtypes.i32
169 Ops.ADD dtypes.i32 [99, 168]
170 Ops.INDEX dtypes.f16 [97, 169]
171 Ops.LOAD dtypes.f16 [170]
172 Ops.CONST dtypes.weakint [] 960
173 Ops.CAST dtypes.i32 [172] dtypes.i32
174 Ops.ADD dtypes.i32 [99, 173]
175 Ops.INDEX dtypes.f16 [97, 174]
176 Ops.LOAD dtypes.f16 [175]
177 Ops.STACK dtypes.f16 [101, 106, 111, 116, 121, 126, 131, 136, 141, 146, 151, 156, 161, 166, 171, 176]
178 Ops.LOAD dtypes.f32 [60]
179 Ops.INDEX dtypes.f32 [59, 35]
180 Ops.LOAD dtypes.f32 [179]
181 Ops.INDEX dtypes.f32 [59, 39]
182 Ops.LOAD dtypes.f32 [181]
183 Ops.INDEX dtypes.f32 [59, 43]
184 Ops.LOAD dtypes.f32 [183]
185 Ops.INDEX dtypes.f32 [59, 7]
186 Ops.LOAD dtypes.f32 [185]
187 Ops.INDEX dtypes.f32 [59, 49]
188 Ops.LOAD dtypes.f32 [187]
189 Ops.INDEX dtypes.f32 [59, 10]
190 Ops.LOAD dtypes.f32 [189]
191 Ops.INDEX dtypes.f32 [59, 55]
192 Ops.LOAD dtypes.f32 [191]
193 Ops.STACK dtypes.f32 [178, 180, 182, 184, 186, 188, 190, 192]
194 Ops.WMMA dtypes.f32 [96, 177, 193] ((16, 16, 16), dtypes.f16, 32, None)
195 Ops.INDEX dtypes.f32 [194, 29]
196 Ops.STORE dtypes.void [60, 195]
197 Ops.INDEX dtypes.f32 [194, 35]
198 Ops.STORE dtypes.void [179, 197]
199 Ops.INDEX dtypes.f32 [194, 39]
200 Ops.STORE dtypes.void [181, 199]
201 Ops.INDEX dtypes.f32 [194, 43]
202 Ops.STORE dtypes.void [183, 201]
203 Ops.INDEX dtypes.f32 [194, 7]
204 Ops.STORE dtypes.void [185, 203]
205 Ops.INDEX dtypes.f32 [194, 49]
206 Ops.STORE dtypes.void [187, 205]
207 Ops.INDEX dtypes.f32 [194, 10]
208 Ops.STORE dtypes.void [189, 207]
209 Ops.INDEX dtypes.f32 [194, 55]
210 Ops.STORE dtypes.void [191, 209]
211 Ops.AFTER dtypes.void [0, 196, 198, 200, 202, 204, 206, 208, 210]
212 Ops.END dtypes.void [211, 58]
213 Ops.AFTER dtypes.f32 [26, 212]
214 Ops.INDEX dtypes.f32 [213, 29]
215 Ops.LOAD dtypes.f32 [214]
216 Ops.CAST dtypes.f16 [215] dtypes.f16
217 Ops.STORE dtypes.void [24, 216]
218 Ops.ADD dtypes.i32 [23, 108]
219 Ops.INDEX dtypes.f16 [2, 218]
220 Ops.INDEX dtypes.f32 [213, 35]
221 Ops.LOAD dtypes.f32 [220]
222 Ops.CAST dtypes.f16 [221] dtypes.f16
223 Ops.STORE dtypes.void [219, 222]
224 Ops.ADD dtypes.i32 [23, 118]
225 Ops.INDEX dtypes.f16 [2, 224]
226 Ops.INDEX dtypes.f32 [213, 39]
227 Ops.LOAD dtypes.f32 [226]
228 Ops.CAST dtypes.f16 [227] dtypes.f16
229 Ops.STORE dtypes.void [225, 228]
230 Ops.ADD dtypes.i32 [23, 128]
231 Ops.INDEX dtypes.f16 [2, 230]
232 Ops.INDEX dtypes.f32 [213, 43]
233 Ops.LOAD dtypes.f32 [232]
234 Ops.CAST dtypes.f16 [233] dtypes.f16
235 Ops.STORE dtypes.void [231, 234]
236 Ops.ADD dtypes.i32 [23, 138]
237 Ops.INDEX dtypes.f16 [2, 236]
238 Ops.INDEX dtypes.f32 [213, 7]
239 Ops.LOAD dtypes.f32 [238]
240 Ops.CAST dtypes.f16 [239] dtypes.f16
241 Ops.STORE dtypes.void [237, 240]
242 Ops.ADD dtypes.i32 [23, 148]
243 Ops.INDEX dtypes.f16 [2, 242]
244 Ops.INDEX dtypes.f32 [213, 49]
245 Ops.LOAD dtypes.f32 [244]
246 Ops.CAST dtypes.f16 [245] dtypes.f16
247 Ops.STORE dtypes.void [243, 246]
248 Ops.ADD dtypes.i32 [23, 158]
249 Ops.INDEX dtypes.f16 [2, 248]
250 Ops.INDEX dtypes.f32 [213, 10]
251 Ops.LOAD dtypes.f32 [250]
252 Ops.CAST dtypes.f16 [251] dtypes.f16
253 Ops.STORE dtypes.void [249, 252]
254 Ops.ADD dtypes.i32 [23, 168]
255 Ops.INDEX dtypes.f16 [2, 254]
256 Ops.INDEX dtypes.f32 [213, 55]
257 Ops.LOAD dtypes.f32 [256]
258 Ops.CAST dtypes.f16 [257] dtypes.f16
259 Ops.STORE dtypes.void [255, 258]
260 Ops.AFTER dtypes.void [0, 217, 223, 229, 235, 241, 247, 253, 259]
261 Ops.SINK dtypes.void [260] KernelInfo(name="r_4_4_32_2_2_2_2_4", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), optimized=True)
262 Ops.SINK dtypes.void [260] KernelInfo(name="r_4_4_32_2_2_2_2_4", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), estimates=Estimates(ops=524288, lds=139264, mem=24576), optimized=True)
263 Ops.LINEAR dtypes.void [1, 2, 61, 97, 25, 26, 0, 3, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32, 34, 35, 36, 38, 39, 40, 42, 43, 44, 46, 48, 49, 50, 52, 54, 55, 56, 62, 63, 79, 87, 88, 102, 103, 107, 108, 112, 113, 117, 118, 122, 123, 127, 128, 132, 133, 137, 138, 142, 143, 147, 148, 152, 153, 157, 158, 162, 163, 167, 168, 172, 173, 33, 37, 41, 45, 47, 51, 53, 57, 58, 64, 65, 66, 67, 72, 73, 74, 80, 81, 82, 89, 90, 91, 98, 99, 100, 101, 104, 105, 106, 109, 110, 111, 114, 115, 116, 119, 120, 121, 124, 125, 126, 129, 130, 131, 134, 135, 136, 139, 140, 141, 144, 145, 146, 149, 150, 151, 154, 155, 156, 159, 160, 161, 164, 165, 166, 169, 170, 171, 174, 175, 176, 59, 60, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 68, 69, 70, 71, 75, 76, 77, 78, 83, 84, 85, 86, 92, 93, 94, 95, 96, 177, 193, 194, 195, 197, 199, 201, 203, 205, 207, 209, 196, 198, 200, 202, 204, 206, 208, 210, 211, 212, 213, 214, 215, 220, 221, 226, 227, 232, 233, 238, 239, 244, 245, 250, 251, 256, 257, 8, 11, 16, 23, 24, 216, 218, 219, 222, 224, 225, 228, 230, 231, 234, 236, 237, 240, 242, 243, 246, 248, 249, 252, 254, 255, 258, 217, 223, 229, 235, 241, 247, 253, 259, 260, 262]
264 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\n#define half _Float16\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef half half4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) half4 make_half4(half x, half y, half z, half w) { return { x, y, z, w }; }\ntypedef half half16 __attribute__((ext_vector_type(16)));\nstatic inline __attribute__((device)) half16 make_half16(half x, half y, half z, half w, half a, half b, half c, half d, half e, half f, half g, half h, half i, half j, half k, half l) { return { x, y, z, w, a, b, c, d, e, f, g, h, i, j, k, l }; }\ntypedef float float8 __attribute__((ext_vector_type(8)));\nstatic inline __attribute__((device)) float8 make_float8(float x, float y, float z, float w, float a, float b, float c, float d) { return { x, y, z, w, a, b, c, d }; }\n#define __WMMA_16_16_16_f16_f32 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) r_4_4_32_2_2_2_2_4(half* data0_4096, half* data1_4096, half* data2_4096) {\n  float buf0[8];\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int gidx1 = __ockl_get_group_id(1); /* 4 */\n  int alu0 = (gidx1<<10);\n  int gidx0 = __ockl_get_group_id(0); /* 4 */\n  int alu1 = (lidx0&15);\n  int alu2 = ((gidx0<<4)+alu1);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  *(buf0+4) = 0.0f;\n  *(buf0+5) = 0.0f;\n  *(buf0+6) = 0.0f;\n  *(buf0+7) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu11 = ((alu1<<6)+alu0+(Lidx0<<4));\n    half4 val0 = (*((half4*)((data1_4096+alu11))));\n    half4 val1 = (*((half4*)((data1_4096+(alu11+4)))));\n    half4 val2 = (*((half4*)((data1_4096+(alu11+8)))));\n    half4 val3 = (*((half4*)((data1_4096+(alu11+12)))));\n    int alu12 = (alu2+(Lidx0<<10));\n    half val4 = (*(data2_4096+alu12));\n    half val5 = (*(data2_4096+(alu12+64)));\n    half val6 = (*(data2_4096+(alu12+128)));\n    half val7 = (*(data2_4096+(alu12+192)));\n    half val8 = (*(data2_4096+(alu12+256)));\n    half val9 = (*(data2_4096+(alu12+320)));\n    half val10 = (*(data2_4096+(alu12+384)));\n    half val11 = (*(data2_4096+(alu12+448)));\n    half val12 = (*(data2_4096+(alu12+512)));\n    half val13 = (*(data2_4096+(alu12+576)));\n    half val14 = (*(data2_4096+(alu12+640)));\n    half val15 = (*(data2_4096+(alu12+704)));\n    half val16 = (*(data2_4096+(alu12+768)));\n    half val17 = (*(data2_4096+(alu12+832)));\n    half val18 = (*(data2_4096+(alu12+896)));\n    half val19 = (*(data2_4096+(alu12+960)));\n    float8 wmma0 = __WMMA_16_16_16_f16_f32(make_half16(val0.x,val0.y,val0.z,val0.w,val1.x,val1.y,val1.z,val1.w,val2.x,val2.y,val2.z,val2.w,val3.x,val3.y,val3.z,val3.w), make_half16(val4,val5,val6,val7,val8,val9,val10,val11,val12,val13,val14,val15,val16,val17,val18,val19), make_float8((*(buf0+0)),(*(buf0+1)),(*(buf0+2)),(*(buf0+3)),(*(buf0+4)),(*(buf0+5)),(*(buf0+6)),(*(buf0+7))));\n    *(buf0+0) = wmma0[0];\n    *(buf0+1) = wmma0[1];\n    *(buf0+2) = wmma0[2];\n    *(buf0+3) = wmma0[3];\n    *(buf0+4) = wmma0[4];\n    *(buf0+5) = wmma0[5];\n    *(buf0+6) = wmma0[6];\n    *(buf0+7) = wmma0[7];\n  }\n  int alu22 = (((lidx0>>4)<<6)+alu0+alu2);\n  *(data0_4096+alu22) = ((half)((*(buf0+0))));\n  *(data0_4096+(alu22+128)) = ((half)((*(buf0+1))));\n  *(data0_4096+(alu22+256)) = ((half)((*(buf0+2))));\n  *(data0_4096+(alu22+384)) = ((half)((*(buf0+3))));\n  *(data0_4096+(alu22+512)) = ((half)((*(buf0+4))));\n  *(data0_4096+(alu22+640)) = ((half)((*(buf0+5))));\n  *(data0_4096+(alu22+768)) = ((half)((*(buf0+6))));\n  *(data0_4096+(alu22+896)) = ((half)((*(buf0+7))));\n}"
265 Ops.PROGRAM dtypes.void [262, 263, 264] ProgramInfo(global_size=(4, 4, 1), local_size=(32, 1, 1), params=(%2, %61, %97), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
266 Ops.SINK dtypes.void [261, 265]

