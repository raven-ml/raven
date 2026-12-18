# tolk D25 D80 D141 D151 D480 golden=2a39b575f937411d2c04de0a96dccc7b
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 64
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 2
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 4
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.SHRINK dtypes.f32 [2, 10, 12]
14 Ops.CONST dtypes.weakfloat [] 1.0
15 Ops.CAST dtypes.f32 [14] dtypes.f32
16 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
17 Ops.AFTER dtypes.f32 [16, 7]
18 Ops.CONST dtypes.weakint [] 0
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.SHRINK dtypes.f32 [17, 19, 12]
21 Ops.CONST dtypes.weakfloat [] 0.0
22 Ops.CAST dtypes.f32 [21] dtypes.f32
23 Ops.STACK dtypes.f32 [22, 22, 22, 22]
24 Ops.STORE dtypes.void [20, 23]
25 Ops.CONST dtypes.weakint [] 10
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.AFTER dtypes.i32 [26, 6]
28 Ops.RANGE dtypes.i32 [27] (AxisType.WEAK, 0, 0, 0)
29 Ops.AFTER dtypes.f32 [16, 24, 28]
30 Ops.SHRINK dtypes.f32 [29, 19, 12]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
33 Ops.AFTER dtypes.f32 [32, 7, 28]
34 Ops.SHRINK dtypes.f32 [33, 19, 12]
35 Ops.STORE dtypes.void [34, 23]
36 Ops.CAST dtypes.i32 [1] dtypes.i32
37 Ops.AFTER dtypes.i32 [36, 28]
38 Ops.RANGE dtypes.i32 [37] (AxisType.WEAK, 0, 0, 0, 256)
39 Ops.AFTER dtypes.f32 [32, 35, 38]
40 Ops.SHRINK dtypes.f32 [39, 19, 12]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.CONST dtypes.weakint [] 163840
43 Ops.PARAM dtypes.f32 [42] ParamArg(slot=1, dtype=dtypes.f32)
44 Ops.CONST dtypes.weakint [] 8
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.SHL dtypes.i32 [28, 45]
47 Ops.SHL dtypes.i32 [38, 9]
48 Ops.ADD dtypes.i32 [46, 47]
49 Ops.CONST dtypes.weakint [] 10240
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.MUL dtypes.i32 [7, 50]
52 Ops.ADD dtypes.i32 [48, 51]
53 Ops.SHRINK dtypes.f32 [43, 52, 12]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.INDEX dtypes.f32 [54, 9]
56 Ops.CONST dtypes.weakint [] 5120
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.ADD dtypes.i32 [52, 57]
59 Ops.SHRINK dtypes.f32 [43, 58, 12]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.INDEX dtypes.f32 [60, 9]
62 Ops.CONST dtypes.weakint [] 3
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.INDEX dtypes.f32 [54, 63]
65 Ops.INDEX dtypes.f32 [60, 63]
66 Ops.STACK dtypes.f32 [55, 61, 64, 65]
67 Ops.INDEX dtypes.f32 [66, 9]
68 Ops.CONST dtypes.weakint [] 2560
69 Ops.CAST dtypes.i32 [68] dtypes.i32
70 Ops.ADD dtypes.i32 [52, 69]
71 Ops.SHRINK dtypes.f32 [43, 70, 12]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.INDEX dtypes.f32 [72, 9]
74 Ops.CONST dtypes.weakint [] 7680
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.ADD dtypes.i32 [52, 75]
77 Ops.SHRINK dtypes.f32 [43, 76, 12]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.INDEX dtypes.f32 [78, 9]
80 Ops.INDEX dtypes.f32 [72, 63]
81 Ops.INDEX dtypes.f32 [78, 63]
82 Ops.STACK dtypes.f32 [73, 79, 80, 81]
83 Ops.INDEX dtypes.f32 [82, 9]
84 Ops.INDEX dtypes.f32 [66, 63]
85 Ops.INDEX dtypes.f32 [82, 63]
86 Ops.STACK dtypes.f32 [67, 83, 84, 85]
87 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
88 Ops.SHRINK dtypes.f32 [87, 10, 12]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.SUB dtypes.f32 [86, 89]
91 Ops.INDEX dtypes.f32 [66, 19]
92 Ops.INDEX dtypes.f32 [82, 19]
93 Ops.CONST dtypes.weakint [] 1
94 Ops.CAST dtypes.i32 [93] dtypes.i32
95 Ops.INDEX dtypes.f32 [66, 94]
96 Ops.INDEX dtypes.f32 [82, 94]
97 Ops.STACK dtypes.f32 [91, 92, 95, 96]
98 Ops.SUB dtypes.f32 [97, 89]
99 Ops.INDEX dtypes.f32 [54, 19]
100 Ops.INDEX dtypes.f32 [60, 19]
101 Ops.INDEX dtypes.f32 [54, 94]
102 Ops.INDEX dtypes.f32 [60, 94]
103 Ops.STACK dtypes.f32 [99, 100, 101, 102]
104 Ops.INDEX dtypes.f32 [103, 9]
105 Ops.INDEX dtypes.f32 [72, 19]
106 Ops.INDEX dtypes.f32 [78, 19]
107 Ops.INDEX dtypes.f32 [72, 94]
108 Ops.INDEX dtypes.f32 [78, 94]
109 Ops.STACK dtypes.f32 [105, 106, 107, 108]
110 Ops.INDEX dtypes.f32 [109, 9]
111 Ops.INDEX dtypes.f32 [103, 63]
112 Ops.INDEX dtypes.f32 [109, 63]
113 Ops.STACK dtypes.f32 [104, 110, 111, 112]
114 Ops.SUB dtypes.f32 [113, 89]
115 Ops.INDEX dtypes.f32 [103, 19]
116 Ops.INDEX dtypes.f32 [109, 19]
117 Ops.INDEX dtypes.f32 [103, 94]
118 Ops.INDEX dtypes.f32 [109, 94]
119 Ops.STACK dtypes.f32 [115, 116, 117, 118]
120 Ops.SUB dtypes.f32 [119, 89]
121 Ops.MUL dtypes.f32 [120, 120]
122 Ops.MULACC dtypes.f32 [114, 114, 121]
123 Ops.MULACC dtypes.f32 [98, 98, 122]
124 Ops.MULACC dtypes.f32 [90, 90, 123]
125 Ops.ADD dtypes.f32 [41, 124]
126 Ops.STORE dtypes.void [40, 125]
127 Ops.AFTER dtypes.void [0, 126]
128 Ops.END dtypes.void [127, 38]
129 Ops.AFTER dtypes.f32 [32, 128]
130 Ops.SHRINK dtypes.f32 [129, 19, 12]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.ADD dtypes.f32 [31, 131]
133 Ops.STORE dtypes.void [30, 132]
134 Ops.AFTER dtypes.void [0, 133]
135 Ops.END dtypes.void [134, 28]
136 Ops.AFTER dtypes.f32 [16, 135]
137 Ops.SHRINK dtypes.f32 [136, 19, 12]
138 Ops.LOAD dtypes.f32 [137]
139 Ops.CONST dtypes.weakfloat [] 0.0003906250058207661
140 Ops.CAST dtypes.f32 [139] dtypes.f32
141 Ops.MUL dtypes.f32 [138, 140]
142 Ops.CONST dtypes.weakfloat [] 9.999999747378752e-06
143 Ops.CAST dtypes.f32 [142] dtypes.f32
144 Ops.ADD dtypes.f32 [141, 143]
145 Ops.SQRT dtypes.f32 [144]
146 Ops.FDIV dtypes.f32 [15, 145]
147 Ops.STORE dtypes.void [13, 146]
148 Ops.AFTER dtypes.void [0, 147]
149 Ops.END dtypes.void [148, 6]
150 Ops.SINK dtypes.void [149] KernelInfo(name="r_16_4_640_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST))), optimized=True, split=(16, 3, 4))
151 Ops.CONST dtypes.weakint [] 40
152 Ops.PARAM dtypes.u8 [151] ParamArg(slot=0, dtype=dtypes.u8, name="args")
153 Ops.BITCAST dtypes.u64 [152] dtypes.u64
154 Ops.INDEX dtypes.u64 [153, 19]
155 Ops.LOAD dtypes.u64 [154]
156 Ops.REFPARAM dtypes.f32 [1, 155] ParamArg(slot=0, dtype=dtypes.f32)
157 Ops.BITCAST dtypes.i32 [152] dtypes.i32
158 Ops.CONST dtypes.weakint [] 6
159 Ops.CAST dtypes.i32 [158] dtypes.i32
160 Ops.INDEX dtypes.i32 [157, 159]
161 Ops.LOAD dtypes.i32 [160]
162 Ops.CONST dtypes.weakint [] 7
163 Ops.CAST dtypes.i32 [162] dtypes.i32
164 Ops.INDEX dtypes.i32 [157, 163]
165 Ops.LOAD dtypes.i32 [164]
166 Ops.SUB dtypes.i32 [165, 161]
167 Ops.RANGE dtypes.i32 [166] (AxisType.WEAK, 1)
168 Ops.ADD dtypes.i32 [161, 167]
169 Ops.SHL dtypes.i32 [168, 9]
170 Ops.SHRINK dtypes.f32 [156, 169, 12]
171 Ops.AFTER dtypes.f32 [16, 168]
172 Ops.SHRINK dtypes.f32 [171, 19, 12]
173 Ops.STORE dtypes.void [172, 23]
174 Ops.AFTER dtypes.i32 [26, 167]
175 Ops.RANGE dtypes.i32 [174] (AxisType.WEAK, 0, 0, 0)
176 Ops.AFTER dtypes.f32 [16, 173, 175]
177 Ops.SHRINK dtypes.f32 [176, 19, 12]
178 Ops.LOAD dtypes.f32 [177]
179 Ops.AFTER dtypes.f32 [32, 168, 175]
180 Ops.SHRINK dtypes.f32 [179, 19, 12]
181 Ops.STORE dtypes.void [180, 23]
182 Ops.AFTER dtypes.i32 [36, 175]
183 Ops.RANGE dtypes.i32 [182] (AxisType.WEAK, 0, 0, 0, 256)
184 Ops.AFTER dtypes.f32 [32, 181, 183]
185 Ops.SHRINK dtypes.f32 [184, 19, 12]
186 Ops.LOAD dtypes.f32 [185]
187 Ops.INDEX dtypes.u64 [153, 94]
188 Ops.LOAD dtypes.u64 [187]
189 Ops.REFPARAM dtypes.f32 [42, 188] ParamArg(slot=1, dtype=dtypes.f32)
190 Ops.SHL dtypes.i32 [175, 45]
191 Ops.SHL dtypes.i32 [183, 9]
192 Ops.ADD dtypes.i32 [190, 191]
193 Ops.MUL dtypes.i32 [168, 50]
194 Ops.ADD dtypes.i32 [192, 193]
195 Ops.SHRINK dtypes.f32 [189, 194, 12]
196 Ops.LOAD dtypes.f32 [195]
197 Ops.INDEX dtypes.f32 [196, 9]
198 Ops.ADD dtypes.i32 [194, 57]
199 Ops.SHRINK dtypes.f32 [189, 198, 12]
200 Ops.LOAD dtypes.f32 [199]
201 Ops.INDEX dtypes.f32 [200, 9]
202 Ops.INDEX dtypes.f32 [196, 63]
203 Ops.INDEX dtypes.f32 [200, 63]
204 Ops.STACK dtypes.f32 [197, 201, 202, 203]
205 Ops.INDEX dtypes.f32 [204, 9]
206 Ops.ADD dtypes.i32 [194, 69]
207 Ops.SHRINK dtypes.f32 [189, 206, 12]
208 Ops.LOAD dtypes.f32 [207]
209 Ops.INDEX dtypes.f32 [208, 9]
210 Ops.ADD dtypes.i32 [194, 75]
211 Ops.SHRINK dtypes.f32 [189, 210, 12]
212 Ops.LOAD dtypes.f32 [211]
213 Ops.INDEX dtypes.f32 [212, 9]
214 Ops.INDEX dtypes.f32 [208, 63]
215 Ops.INDEX dtypes.f32 [212, 63]
216 Ops.STACK dtypes.f32 [209, 213, 214, 215]
217 Ops.INDEX dtypes.f32 [216, 9]
218 Ops.INDEX dtypes.f32 [204, 63]
219 Ops.INDEX dtypes.f32 [216, 63]
220 Ops.STACK dtypes.f32 [205, 217, 218, 219]
221 Ops.INDEX dtypes.u64 [153, 9]
222 Ops.LOAD dtypes.u64 [221]
223 Ops.REFPARAM dtypes.f32 [1, 222] ParamArg(slot=2, dtype=dtypes.f32)
224 Ops.SHRINK dtypes.f32 [223, 169, 12]
225 Ops.LOAD dtypes.f32 [224]
226 Ops.SUB dtypes.f32 [220, 225]
227 Ops.INDEX dtypes.f32 [204, 19]
228 Ops.INDEX dtypes.f32 [216, 19]
229 Ops.INDEX dtypes.f32 [204, 94]
230 Ops.INDEX dtypes.f32 [216, 94]
231 Ops.STACK dtypes.f32 [227, 228, 229, 230]
232 Ops.SUB dtypes.f32 [231, 225]
233 Ops.INDEX dtypes.f32 [196, 19]
234 Ops.INDEX dtypes.f32 [200, 19]
235 Ops.INDEX dtypes.f32 [196, 94]
236 Ops.INDEX dtypes.f32 [200, 94]
237 Ops.STACK dtypes.f32 [233, 234, 235, 236]
238 Ops.INDEX dtypes.f32 [237, 9]
239 Ops.INDEX dtypes.f32 [208, 19]
240 Ops.INDEX dtypes.f32 [212, 19]
241 Ops.INDEX dtypes.f32 [208, 94]
242 Ops.INDEX dtypes.f32 [212, 94]
243 Ops.STACK dtypes.f32 [239, 240, 241, 242]
244 Ops.INDEX dtypes.f32 [243, 9]
245 Ops.INDEX dtypes.f32 [237, 63]
246 Ops.INDEX dtypes.f32 [243, 63]
247 Ops.STACK dtypes.f32 [238, 244, 245, 246]
248 Ops.SUB dtypes.f32 [247, 225]
249 Ops.INDEX dtypes.f32 [237, 19]
250 Ops.INDEX dtypes.f32 [243, 19]
251 Ops.INDEX dtypes.f32 [237, 94]
252 Ops.INDEX dtypes.f32 [243, 94]
253 Ops.STACK dtypes.f32 [249, 250, 251, 252]
254 Ops.SUB dtypes.f32 [253, 225]
255 Ops.MUL dtypes.f32 [254, 254]
256 Ops.MULACC dtypes.f32 [248, 248, 255]
257 Ops.MULACC dtypes.f32 [232, 232, 256]
258 Ops.MULACC dtypes.f32 [226, 226, 257]
259 Ops.ADD dtypes.f32 [186, 258]
260 Ops.STORE dtypes.void [185, 259]
261 Ops.AFTER dtypes.void [0, 260]
262 Ops.END dtypes.void [261, 183]
263 Ops.AFTER dtypes.f32 [32, 262]
264 Ops.SHRINK dtypes.f32 [263, 19, 12]
265 Ops.LOAD dtypes.f32 [264]
266 Ops.ADD dtypes.f32 [178, 265]
267 Ops.STORE dtypes.void [177, 266]
268 Ops.AFTER dtypes.void [0, 267]
269 Ops.END dtypes.void [268, 175]
270 Ops.AFTER dtypes.f32 [16, 269]
271 Ops.SHRINK dtypes.f32 [270, 19, 12]
272 Ops.LOAD dtypes.f32 [271]
273 Ops.MUL dtypes.f32 [272, 140]
274 Ops.ADD dtypes.f32 [273, 143]
275 Ops.SQRT dtypes.f32 [274]
276 Ops.FDIV dtypes.f32 [15, 275]
277 Ops.STORE dtypes.void [170, 276]
278 Ops.AFTER dtypes.void [0, 277]
279 Ops.END dtypes.void [278, 167]
280 Ops.SINK dtypes.void [279] KernelInfo(name="r_16_4_640_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=492416, lds=655872, mem=655872), optimized=True, split=(16, 3, 4))
281 Ops.LINEAR dtypes.void [151, 152, 11, 16, 32, 153, 18, 19, 154, 155, 157, 158, 159, 160, 161, 162, 163, 164, 165, 93, 94, 187, 188, 8, 9, 221, 222, 0, 1, 156, 166, 12, 14, 15, 21, 22, 23, 25, 26, 36, 42, 189, 44, 45, 49, 50, 56, 57, 62, 63, 68, 69, 74, 75, 223, 139, 140, 142, 143, 167, 168, 169, 224, 225, 171, 172, 174, 193, 173, 175, 179, 180, 182, 190, 181, 183, 184, 185, 186, 191, 192, 194, 195, 196, 198, 199, 200, 206, 207, 208, 210, 211, 212, 197, 201, 202, 203, 204, 205, 209, 213, 214, 215, 216, 217, 218, 219, 220, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 176, 177, 178, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 170, 273, 274, 275, 276, 277, 278, 279, 280]
282 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n#if !__has_builtin(__builtin_elementwise_sqrt)\n#define __builtin_elementwise_sqrt tolk_lanes_sqrt\nstatic inline __attribute__((overloadable, always_inline)) float4 tolk_lanes_sqrt(float4 a) { return (float4){__builtin_sqrtf(a[0]), __builtin_sqrtf(a[1]), __builtin_sqrtf(a[2]), __builtin_sqrtf(a[3])}; }\n#endif\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float4 tolk_lanes_fma(float4 a, float4 b, float4 c) { return (float4){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_16_4_640_4(unsigned char* restrict args_40) {\n  float buf0[4];\n  float buf1[4];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  float4 cast0 = (float4){0.0f,0.0f,0.0f,0.0f};\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0<<2);\n    float4 val5 = (*((float4*)((((float*)(val4))+alu1))));\n    *((float4*)((buf0+0))) = cast0;\n    for (int Lidx0_0_0 = 0; Lidx0_0_0 < 10; Lidx0_0_0++) {\n      *((float4*)((buf1+0))) = cast0;\n      for (int Lidx0_0_0_256 = 0; Lidx0_0_0_256 < 64; Lidx0_0_0_256++) {\n        int alu4 = ((Lidx0_0_0<<8)+(Lidx0_0_0_256<<2)+(alu0*10240));\n        float4 val6 = (*((float4*)((((float*)(val3))+alu4))));\n        float4 val7 = (*((float4*)((((float*)(val3))+(alu4+5120)))));\n        float4 val8 = (*((float4*)((((float*)(val3))+(alu4+2560)))));\n        float4 val9 = (*((float4*)((((float*)(val3))+(alu4+7680)))));\n        float4 cast1 = ((float4)__builtin_shufflevector(val6, val7, 2, 6, 3, 7));\n        float4 cast2 = ((float4)__builtin_shufflevector(val8, val9, 2, 6, 3, 7));\n        float4 alu5 = (((float4)__builtin_shufflevector(cast1, cast2, 2, 6, 3, 7))-val5);\n        float4 alu6 = (((float4)__builtin_shufflevector(cast1, cast2, 0, 4, 1, 5))-val5);\n        float4 cast3 = ((float4)__builtin_shufflevector(val6, val7, 0, 4, 1, 5));\n        float4 cast4 = ((float4)__builtin_shufflevector(val8, val9, 0, 4, 1, 5));\n        float4 alu7 = (((float4)__builtin_shufflevector(cast3, cast4, 2, 6, 3, 7))-val5);\n        float4 alu8 = (((float4)__builtin_shufflevector(cast3, cast4, 0, 4, 1, 5))-val5);\n        *((float4*)((buf1+0))) = ((*((float4*)((buf1+0))))+__builtin_elementwise_fma(alu5, alu5, __builtin_elementwise_fma(alu6, alu6, __builtin_elementwise_fma(alu7, alu7, (alu8*alu8)))));\n      }\n      *((float4*)((buf0+0))) = ((*((float4*)((buf0+0))))+(*((float4*)((buf1+0)))));\n    }\n    *((float4*)((((float*)(val0))+alu1))) = (1.0f/__builtin_elementwise_sqrt((((*((float4*)((buf0+0))))*0.0003906250058207661f)+9.999999747378752e-06f)));\n  }\n}\n"
283 Ops.PROGRAM dtypes.void [280, 281, 282] ProgramInfo(global_size=(16, 1, 1), params=(%2, %43, %87, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
284 Ops.SINK dtypes.void [150, 283]

