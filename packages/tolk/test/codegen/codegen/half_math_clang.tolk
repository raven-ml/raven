# tolk D126 D141 D151 D342 golden=cdff45d6c2c4720d54f50f1706aac69c
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CONST dtypes.weakint [] 4
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SHRINK dtypes.f32 [1, 3, 5]
7 Ops.PARAM dtypes.f16 [0] ParamArg(slot=1, dtype=dtypes.f16)
8 Ops.CONST dtypes.weakint [] 8
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHRINK dtypes.f16 [7, 3, 9]
11 Ops.LOAD dtypes.f16 [10]
12 Ops.INDEX dtypes.f16 [11, 3]
13 Ops.CONST dtypes.weakint [] 1
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.INDEX dtypes.f16 [11, 14]
16 Ops.CONST dtypes.weakint [] 2
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.f16 [11, 17]
19 Ops.CONST dtypes.weakint [] 3
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.INDEX dtypes.f16 [11, 20]
22 Ops.INDEX dtypes.f16 [11, 5]
23 Ops.CONST dtypes.weakint [] 5
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.f16 [11, 24]
26 Ops.CONST dtypes.weakint [] 6
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.INDEX dtypes.f16 [11, 27]
29 Ops.CONST dtypes.weakint [] 7
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.INDEX dtypes.f16 [11, 30]
32 Ops.SHRINK dtypes.f16 [7, 9, 9]
33 Ops.LOAD dtypes.f16 [32]
34 Ops.INDEX dtypes.f16 [33, 3]
35 Ops.INDEX dtypes.f16 [33, 14]
36 Ops.INDEX dtypes.f16 [33, 17]
37 Ops.INDEX dtypes.f16 [33, 20]
38 Ops.INDEX dtypes.f16 [33, 5]
39 Ops.INDEX dtypes.f16 [33, 24]
40 Ops.INDEX dtypes.f16 [33, 27]
41 Ops.INDEX dtypes.f16 [33, 30]
42 Ops.STACK dtypes.f16 [12, 15, 18, 21, 22, 25, 28, 31, 34, 35, 36, 37, 38, 39, 40, 41]
43 Ops.CAST dtypes.f32 [42] dtypes.f32
44 Ops.CMPNE dtypes.bool [43, 43]
45 Ops.CONST dtypes.weakfloat [] nan
46 Ops.CAST dtypes.f32 [45] dtypes.f32
47 Ops.CONST dtypes.weakfloat [] -150.0
48 Ops.CAST dtypes.f32 [47] dtypes.f32
49 Ops.CMPLT dtypes.bool [43, 48]
50 Ops.CONST dtypes.weakfloat [] 0.0
51 Ops.CAST dtypes.f32 [50] dtypes.f32
52 Ops.CONST dtypes.weakfloat [] 128.0
53 Ops.CAST dtypes.f32 [52] dtypes.f32
54 Ops.CMPLT dtypes.bool [43, 53]
55 Ops.CONST dtypes.bool [] False
56 Ops.CAST dtypes.bool [55] dtypes.bool
57 Ops.CMPEQ dtypes.bool [54, 56]
58 Ops.CONST dtypes.weakfloat [] inf
59 Ops.CAST dtypes.f32 [58] dtypes.f32
60 Ops.CONST dtypes.weakfloat [] 0.00015359208919107914
61 Ops.CAST dtypes.f32 [60] dtypes.f32
62 Ops.CMPNE dtypes.bool [43, 59]
63 Ops.CONST dtypes.weakfloat [] -inf
64 Ops.CAST dtypes.f32 [63] dtypes.f32
65 Ops.CMPNE dtypes.bool [43, 64]
66 Ops.WHERE dtypes.f32 [65, 43, 51]
67 Ops.WHERE dtypes.f32 [44, 51, 66]
68 Ops.WHERE dtypes.f32 [62, 67, 51]
69 Ops.CMPLT dtypes.bool [68, 51]
70 Ops.CONST dtypes.weakfloat [] -0.5
71 Ops.CAST dtypes.f32 [70] dtypes.f32
72 Ops.CONST dtypes.weakfloat [] 0.5
73 Ops.CAST dtypes.f32 [72] dtypes.f32
74 Ops.WHERE dtypes.f32 [69, 71, 73]
75 Ops.ADD dtypes.f32 [68, 74]
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.CAST dtypes.f32 [76] dtypes.f32
78 Ops.SUB dtypes.f32 [68, 77]
79 Ops.CONST dtypes.weakfloat [] 0.0013392627006396651
80 Ops.CAST dtypes.f32 [79] dtypes.f32
81 Ops.MULACC dtypes.f32 [61, 78, 80]
82 Ops.CONST dtypes.weakfloat [] 0.009618384763598442
83 Ops.CAST dtypes.f32 [82] dtypes.f32
84 Ops.MULACC dtypes.f32 [81, 78, 83]
85 Ops.CONST dtypes.weakfloat [] 0.055503472685813904
86 Ops.CAST dtypes.f32 [85] dtypes.f32
87 Ops.MULACC dtypes.f32 [84, 78, 86]
88 Ops.CONST dtypes.weakfloat [] 0.24022644758224487
89 Ops.CAST dtypes.f32 [88] dtypes.f32
90 Ops.MULACC dtypes.f32 [87, 78, 89]
91 Ops.CONST dtypes.weakfloat [] 0.6931471824645996
92 Ops.CAST dtypes.f32 [91] dtypes.f32
93 Ops.MULACC dtypes.f32 [90, 78, 92]
94 Ops.CONST dtypes.weakfloat [] 1.0
95 Ops.CAST dtypes.f32 [94] dtypes.f32
96 Ops.MULACC dtypes.f32 [93, 78, 95]
97 Ops.SHR dtypes.i32 [76, 14]
98 Ops.CONST dtypes.weakint [] 127
99 Ops.CAST dtypes.i32 [98] dtypes.i32
100 Ops.ADD dtypes.i32 [97, 99]
101 Ops.CAST dtypes.u32 [100] dtypes.u32
102 Ops.CONST dtypes.weakint [] 23
103 Ops.CAST dtypes.u32 [102] dtypes.u32
104 Ops.SHL dtypes.u32 [101, 103]
105 Ops.CAST dtypes.i32 [104] dtypes.i32
106 Ops.BITCAST dtypes.f32 [105] dtypes.f32
107 Ops.MUL dtypes.f32 [96, 106]
108 Ops.CAST dtypes.u32 [76] dtypes.u32
109 Ops.CAST dtypes.u32 [97] dtypes.u32
110 Ops.SUB dtypes.u32 [108, 109]
111 Ops.CAST dtypes.i32 [110] dtypes.i32
112 Ops.CAST dtypes.u32 [111] dtypes.u32
113 Ops.CAST dtypes.u32 [98] dtypes.u32
114 Ops.ADD dtypes.u32 [112, 113]
115 Ops.CAST dtypes.i32 [114] dtypes.i32
116 Ops.CAST dtypes.u32 [115] dtypes.u32
117 Ops.SHL dtypes.u32 [116, 103]
118 Ops.CAST dtypes.i32 [117] dtypes.i32
119 Ops.BITCAST dtypes.f32 [118] dtypes.f32
120 Ops.MUL dtypes.f32 [107, 119]
121 Ops.WHERE dtypes.f32 [57, 59, 120]
122 Ops.WHERE dtypes.f32 [49, 51, 121]
123 Ops.WHERE dtypes.f32 [44, 46, 122]
124 Ops.CAST dtypes.f16 [123] dtypes.f16
125 Ops.PARAM dtypes.f16 [0] ParamArg(slot=2, dtype=dtypes.f16)
126 Ops.SHRINK dtypes.f16 [125, 3, 9]
127 Ops.LOAD dtypes.f16 [126]
128 Ops.INDEX dtypes.f16 [127, 3]
129 Ops.INDEX dtypes.f16 [127, 14]
130 Ops.INDEX dtypes.f16 [127, 17]
131 Ops.INDEX dtypes.f16 [127, 20]
132 Ops.INDEX dtypes.f16 [127, 5]
133 Ops.INDEX dtypes.f16 [127, 24]
134 Ops.INDEX dtypes.f16 [127, 27]
135 Ops.INDEX dtypes.f16 [127, 30]
136 Ops.SHRINK dtypes.f16 [125, 9, 9]
137 Ops.LOAD dtypes.f16 [136]
138 Ops.INDEX dtypes.f16 [137, 3]
139 Ops.INDEX dtypes.f16 [137, 14]
140 Ops.INDEX dtypes.f16 [137, 17]
141 Ops.INDEX dtypes.f16 [137, 20]
142 Ops.INDEX dtypes.f16 [137, 5]
143 Ops.INDEX dtypes.f16 [137, 24]
144 Ops.INDEX dtypes.f16 [137, 27]
145 Ops.INDEX dtypes.f16 [137, 30]
146 Ops.STACK dtypes.f16 [128, 129, 130, 131, 132, 133, 134, 135, 138, 139, 140, 141, 142, 143, 144, 145]
147 Ops.SQRT dtypes.f16 [146]
148 Ops.ADD dtypes.f16 [124, 147]
149 Ops.CAST dtypes.f32 [148] dtypes.f32
150 Ops.INDEX dtypes.f32 [149, 3]
151 Ops.INDEX dtypes.f32 [149, 14]
152 Ops.INDEX dtypes.f32 [149, 17]
153 Ops.INDEX dtypes.f32 [149, 20]
154 Ops.STACK dtypes.f32 [150, 151, 152, 153]
155 Ops.STORE dtypes.void [6, 154]
156 Ops.SHRINK dtypes.f32 [1, 5, 5]
157 Ops.INDEX dtypes.f32 [149, 5]
158 Ops.INDEX dtypes.f32 [149, 24]
159 Ops.INDEX dtypes.f32 [149, 27]
160 Ops.INDEX dtypes.f32 [149, 30]
161 Ops.STACK dtypes.f32 [157, 158, 159, 160]
162 Ops.STORE dtypes.void [156, 161]
163 Ops.SHRINK dtypes.f32 [1, 9, 5]
164 Ops.INDEX dtypes.f32 [149, 9]
165 Ops.CONST dtypes.weakint [] 9
166 Ops.CAST dtypes.i32 [165] dtypes.i32
167 Ops.INDEX dtypes.f32 [149, 166]
168 Ops.CONST dtypes.weakint [] 10
169 Ops.CAST dtypes.i32 [168] dtypes.i32
170 Ops.INDEX dtypes.f32 [149, 169]
171 Ops.CONST dtypes.weakint [] 11
172 Ops.CAST dtypes.i32 [171] dtypes.i32
173 Ops.INDEX dtypes.f32 [149, 172]
174 Ops.STACK dtypes.f32 [164, 167, 170, 173]
175 Ops.STORE dtypes.void [163, 174]
176 Ops.CONST dtypes.weakint [] 12
177 Ops.CAST dtypes.i32 [176] dtypes.i32
178 Ops.SHRINK dtypes.f32 [1, 177, 5]
179 Ops.INDEX dtypes.f32 [149, 177]
180 Ops.CONST dtypes.weakint [] 13
181 Ops.CAST dtypes.i32 [180] dtypes.i32
182 Ops.INDEX dtypes.f32 [149, 181]
183 Ops.CONST dtypes.weakint [] 14
184 Ops.CAST dtypes.i32 [183] dtypes.i32
185 Ops.INDEX dtypes.f32 [149, 184]
186 Ops.CONST dtypes.weakint [] 15
187 Ops.CAST dtypes.i32 [186] dtypes.i32
188 Ops.INDEX dtypes.f32 [149, 187]
189 Ops.STACK dtypes.f32 [179, 182, 185, 188]
190 Ops.STORE dtypes.void [178, 189]
191 Ops.SINK dtypes.void [155, 155, 155, 155, 162, 162, 162, 162, 175, 175, 175, 175, 190, 190, 190, 190] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), optimized=True)
192 Ops.CONST dtypes.weakint [] 24
193 Ops.PARAM dtypes.u8 [192] ParamArg(slot=0, dtype=dtypes.u8, name="args")
194 Ops.BITCAST dtypes.u64 [193] dtypes.u64
195 Ops.INDEX dtypes.u64 [194, 3]
196 Ops.LOAD dtypes.u64 [195]
197 Ops.REFPARAM dtypes.f32 [0, 196] ParamArg(slot=0, dtype=dtypes.f32)
198 Ops.SHRINK dtypes.f32 [197, 3, 5]
199 Ops.INDEX dtypes.u64 [194, 14]
200 Ops.LOAD dtypes.u64 [199]
201 Ops.REFPARAM dtypes.f16 [0, 200] ParamArg(slot=1, dtype=dtypes.f16)
202 Ops.SHRINK dtypes.f16 [201, 3, 9]
203 Ops.LOAD dtypes.f16 [202]
204 Ops.INDEX dtypes.f16 [203, 3]
205 Ops.INDEX dtypes.f16 [203, 14]
206 Ops.INDEX dtypes.f16 [203, 17]
207 Ops.INDEX dtypes.f16 [203, 20]
208 Ops.INDEX dtypes.f16 [203, 5]
209 Ops.INDEX dtypes.f16 [203, 24]
210 Ops.INDEX dtypes.f16 [203, 27]
211 Ops.INDEX dtypes.f16 [203, 30]
212 Ops.SHRINK dtypes.f16 [201, 9, 9]
213 Ops.LOAD dtypes.f16 [212]
214 Ops.INDEX dtypes.f16 [213, 3]
215 Ops.INDEX dtypes.f16 [213, 14]
216 Ops.INDEX dtypes.f16 [213, 17]
217 Ops.INDEX dtypes.f16 [213, 20]
218 Ops.INDEX dtypes.f16 [213, 5]
219 Ops.INDEX dtypes.f16 [213, 24]
220 Ops.INDEX dtypes.f16 [213, 27]
221 Ops.INDEX dtypes.f16 [213, 30]
222 Ops.STACK dtypes.f16 [204, 205, 206, 207, 208, 209, 210, 211, 214, 215, 216, 217, 218, 219, 220, 221]
223 Ops.CAST dtypes.f32 [222] dtypes.f32
224 Ops.CMPNE dtypes.bool [223, 223]
225 Ops.CMPLT dtypes.bool [223, 48]
226 Ops.CMPLT dtypes.bool [223, 53]
227 Ops.CMPEQ dtypes.bool [226, 56]
228 Ops.CMPNE dtypes.bool [223, 59]
229 Ops.CMPNE dtypes.bool [223, 64]
230 Ops.WHERE dtypes.f32 [229, 223, 51]
231 Ops.WHERE dtypes.f32 [224, 51, 230]
232 Ops.WHERE dtypes.f32 [228, 231, 51]
233 Ops.CMPLT dtypes.bool [232, 51]
234 Ops.WHERE dtypes.f32 [233, 71, 73]
235 Ops.ADD dtypes.f32 [232, 234]
236 Ops.CAST dtypes.i32 [235] dtypes.i32
237 Ops.CAST dtypes.f32 [236] dtypes.f32
238 Ops.SUB dtypes.f32 [232, 237]
239 Ops.MULACC dtypes.f32 [61, 238, 80]
240 Ops.MULACC dtypes.f32 [239, 238, 83]
241 Ops.MULACC dtypes.f32 [240, 238, 86]
242 Ops.MULACC dtypes.f32 [241, 238, 89]
243 Ops.MULACC dtypes.f32 [242, 238, 92]
244 Ops.MULACC dtypes.f32 [243, 238, 95]
245 Ops.SHR dtypes.i32 [236, 14]
246 Ops.ADD dtypes.i32 [245, 99]
247 Ops.CAST dtypes.u32 [246] dtypes.u32
248 Ops.SHL dtypes.u32 [247, 103]
249 Ops.CAST dtypes.i32 [248] dtypes.i32
250 Ops.BITCAST dtypes.f32 [249] dtypes.f32
251 Ops.MUL dtypes.f32 [244, 250]
252 Ops.CAST dtypes.u32 [236] dtypes.u32
253 Ops.CAST dtypes.u32 [245] dtypes.u32
254 Ops.SUB dtypes.u32 [252, 253]
255 Ops.CAST dtypes.i32 [254] dtypes.i32
256 Ops.CAST dtypes.u32 [255] dtypes.u32
257 Ops.ADD dtypes.u32 [256, 113]
258 Ops.CAST dtypes.i32 [257] dtypes.i32
259 Ops.CAST dtypes.u32 [258] dtypes.u32
260 Ops.SHL dtypes.u32 [259, 103]
261 Ops.CAST dtypes.i32 [260] dtypes.i32
262 Ops.BITCAST dtypes.f32 [261] dtypes.f32
263 Ops.MUL dtypes.f32 [251, 262]
264 Ops.WHERE dtypes.f32 [227, 59, 263]
265 Ops.WHERE dtypes.f32 [225, 51, 264]
266 Ops.WHERE dtypes.f32 [224, 46, 265]
267 Ops.CAST dtypes.f16 [266] dtypes.f16
268 Ops.INDEX dtypes.u64 [194, 17]
269 Ops.LOAD dtypes.u64 [268]
270 Ops.REFPARAM dtypes.f16 [0, 269] ParamArg(slot=2, dtype=dtypes.f16)
271 Ops.SHRINK dtypes.f16 [270, 3, 9]
272 Ops.LOAD dtypes.f16 [271]
273 Ops.INDEX dtypes.f16 [272, 3]
274 Ops.INDEX dtypes.f16 [272, 14]
275 Ops.INDEX dtypes.f16 [272, 17]
276 Ops.INDEX dtypes.f16 [272, 20]
277 Ops.INDEX dtypes.f16 [272, 5]
278 Ops.INDEX dtypes.f16 [272, 24]
279 Ops.INDEX dtypes.f16 [272, 27]
280 Ops.INDEX dtypes.f16 [272, 30]
281 Ops.SHRINK dtypes.f16 [270, 9, 9]
282 Ops.LOAD dtypes.f16 [281]
283 Ops.INDEX dtypes.f16 [282, 3]
284 Ops.INDEX dtypes.f16 [282, 14]
285 Ops.INDEX dtypes.f16 [282, 17]
286 Ops.INDEX dtypes.f16 [282, 20]
287 Ops.INDEX dtypes.f16 [282, 5]
288 Ops.INDEX dtypes.f16 [282, 24]
289 Ops.INDEX dtypes.f16 [282, 27]
290 Ops.INDEX dtypes.f16 [282, 30]
291 Ops.STACK dtypes.f16 [273, 274, 275, 276, 277, 278, 279, 280, 283, 284, 285, 286, 287, 288, 289, 290]
292 Ops.SQRT dtypes.f16 [291]
293 Ops.ADD dtypes.f16 [267, 292]
294 Ops.CAST dtypes.f32 [293] dtypes.f32
295 Ops.INDEX dtypes.f32 [294, 3]
296 Ops.INDEX dtypes.f32 [294, 14]
297 Ops.INDEX dtypes.f32 [294, 17]
298 Ops.INDEX dtypes.f32 [294, 20]
299 Ops.STACK dtypes.f32 [295, 296, 297, 298]
300 Ops.STORE dtypes.void [198, 299]
301 Ops.SHRINK dtypes.f32 [197, 5, 5]
302 Ops.INDEX dtypes.f32 [294, 5]
303 Ops.INDEX dtypes.f32 [294, 24]
304 Ops.INDEX dtypes.f32 [294, 27]
305 Ops.INDEX dtypes.f32 [294, 30]
306 Ops.STACK dtypes.f32 [302, 303, 304, 305]
307 Ops.STORE dtypes.void [301, 306]
308 Ops.SHRINK dtypes.f32 [197, 9, 5]
309 Ops.INDEX dtypes.f32 [294, 9]
310 Ops.INDEX dtypes.f32 [294, 166]
311 Ops.INDEX dtypes.f32 [294, 169]
312 Ops.INDEX dtypes.f32 [294, 172]
313 Ops.STACK dtypes.f32 [309, 310, 311, 312]
314 Ops.STORE dtypes.void [308, 313]
315 Ops.SHRINK dtypes.f32 [197, 177, 5]
316 Ops.INDEX dtypes.f32 [294, 177]
317 Ops.INDEX dtypes.f32 [294, 181]
318 Ops.INDEX dtypes.f32 [294, 184]
319 Ops.INDEX dtypes.f32 [294, 187]
320 Ops.STACK dtypes.f32 [316, 317, 318, 319]
321 Ops.STORE dtypes.void [315, 320]
322 Ops.SINK dtypes.void [300, 300, 300, 300, 307, 307, 307, 307, 314, 314, 314, 314, 321, 321, 321, 321] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=608, lds=128, mem=128), optimized=True)
323 Ops.LINEAR dtypes.void [192, 193, 194, 2, 3, 195, 196, 13, 14, 199, 200, 0, 201, 8, 9, 202, 203, 212, 213, 16, 17, 268, 269, 270, 271, 272, 281, 282, 197, 4, 5, 198, 204, 205, 206, 19, 20, 207, 208, 23, 24, 209, 26, 27, 210, 29, 30, 211, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 45, 46, 47, 48, 225, 50, 51, 52, 53, 226, 55, 56, 227, 58, 59, 60, 61, 228, 63, 64, 229, 230, 231, 232, 233, 70, 71, 72, 73, 234, 235, 236, 237, 238, 79, 80, 239, 82, 83, 240, 85, 86, 241, 88, 89, 242, 91, 92, 243, 94, 95, 244, 245, 98, 99, 246, 247, 102, 103, 248, 249, 250, 251, 252, 253, 254, 255, 256, 113, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 273, 274, 275, 276, 277, 278, 279, 280, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 301, 302, 303, 304, 305, 306, 308, 309, 165, 166, 310, 168, 169, 311, 171, 172, 312, 313, 176, 177, 315, 316, 180, 181, 317, 183, 184, 318, 186, 187, 319, 320, 300, 307, 314, 321, 322]
324 Ops.SOURCE dtypes.void [] "typedef __fp16 __fp168 __attribute__((aligned(2),ext_vector_type(8)));\ntypedef __fp16 __fp1616 __attribute__((aligned(2),ext_vector_type(16)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n#if !__has_builtin(__builtin_elementwise_sqrt)\n#define __builtin_elementwise_sqrt tolk_lanes_sqrt\nstatic inline __attribute__((overloadable, always_inline)) __fp1616 tolk_lanes_sqrt(__fp1616 a) { return (__fp1616){__builtin_sqrtf(a[0]), __builtin_sqrtf(a[1]), __builtin_sqrtf(a[2]), __builtin_sqrtf(a[3]), __builtin_sqrtf(a[4]), __builtin_sqrtf(a[5]), __builtin_sqrtf(a[6]), __builtin_sqrtf(a[7]), __builtin_sqrtf(a[8]), __builtin_sqrtf(a[9]), __builtin_sqrtf(a[10]), __builtin_sqrtf(a[11]), __builtin_sqrtf(a[12]), __builtin_sqrtf(a[13]), __builtin_sqrtf(a[14]), __builtin_sqrtf(a[15])}; }\n#endif\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float16 tolk_lanes_fma(float16 a, float16 b, float16 c) { return (float16){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7]), __builtin_fmaf(a[8], b[8], c[8]), __builtin_fmaf(a[9], b[9], c[9]), __builtin_fmaf(a[10], b[10], c[10]), __builtin_fmaf(a[11], b[11], c[11]), __builtin_fmaf(a[12], b[12], c[12]), __builtin_fmaf(a[13], b[13], c[13]), __builtin_fmaf(a[14], b[14], c[14]), __builtin_fmaf(a[15], b[15], c[15])}; }\n#endif\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  __fp168 val2 = (*((__fp168*)((((__fp16*)(val1))+0))));\n  __fp168 val3 = (*((__fp168*)((((__fp16*)(val1))+8))));\n  unsigned long val4 = (*(((unsigned long*)(args_24))+2));\n  __fp168 val5 = (*((__fp168*)((((__fp16*)(val4))+0))));\n  __fp168 val6 = (*((__fp168*)((((__fp16*)(val4))+8))));\n  float16 cast0 = __builtin_convertvector(((__fp1616)__builtin_shufflevector(val2, val3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)), float16);\n  int16 alu0 = (cast0!=cast0);\n  float16 alu1 = ((cast0!=((float)(-__builtin_inff())))?cast0:0.0f);\n  float16 alu2 = (alu0?0.0f:alu1);\n  float16 alu3 = ((cast0!=((float)(__builtin_inff())))?alu2:0.0f);\n  float16 alu4 = ((alu3<0.0f)?((float16)(-0.5f)):0.5f);\n  int16 cast1 = __builtin_convertvector((alu3+alu4), int16);\n  float16 cast2 = __builtin_convertvector(cast1, float16);\n  float16 alu5 = (alu3-cast2);\n  int16 alu6 = (cast1>>1);\n  unsigned_int16 cast3 = __builtin_convertvector((alu6+127), unsigned_int16);\n  int16 cast4 = __builtin_convertvector((cast3<<23u), int16);\n  unsigned_int16 cast5 = __builtin_convertvector(cast1, unsigned_int16);\n  unsigned_int16 cast6 = __builtin_convertvector(alu6, unsigned_int16);\n  int16 cast7 = __builtin_convertvector((cast5-cast6), int16);\n  unsigned_int16 cast8 = __builtin_convertvector(cast7, unsigned_int16);\n  int16 cast9 = __builtin_convertvector((cast8+127u), int16);\n  unsigned_int16 cast10 = __builtin_convertvector(cast9, unsigned_int16);\n  int16 cast11 = __builtin_convertvector((cast10<<23u), int16);\n  float16 alu7 = ((~((cast0<128.0f)^0))?((float)(__builtin_inff())):(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(((float16)(0.00015359208919107914f)), alu5, ((float16)(0.0013392627006396651f))), alu5, ((float16)(0.009618384763598442f))), alu5, ((float16)(0.055503472685813904f))), alu5, ((float16)(0.24022644758224487f))), alu5, ((float16)(0.6931471824645996f))), alu5, ((float16)(1.0f)))*((float16)((int16)(cast4)))*((float16)((int16)(cast11)))));\n  float16 alu8 = ((cast0<-150.0f)?0.0f:alu7);\n  float16 alu9 = (alu0?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu8);\n  __fp1616 cast12 = __builtin_convertvector(alu9, __fp1616);\n  float16 cast13 = __builtin_convertvector((cast12+__builtin_elementwise_sqrt(((__fp1616)__builtin_shufflevector(val5, val6, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)))), float16);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(cast13, cast13, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(cast13, cast13, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(cast13, cast13, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(cast13, cast13, 12, 13, 14, 15));\n}\n"
325 Ops.PROGRAM dtypes.void [322, 323, 324] ProgramInfo(params=(%1, %7, %125), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
326 Ops.SINK dtypes.void [191, 325]

