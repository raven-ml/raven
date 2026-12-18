# tolk D89 D342 D527 golden=6cebb232a241b357e9ffee6ef1716753
0 Ops.CONST dtypes.weakint [] 6
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CONST dtypes.weakint [] 4
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SHRINK dtypes.f32 [1, 3, 5]
7 Ops.CONST dtypes.weakint [] 95040
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=3, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] -1
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.CONST dtypes.weakint [] 3
12 Ops.PARAM dtypes.i32 [11] ParamArg(slot=1, dtype=dtypes.i32)
13 Ops.CONST dtypes.weakint [] 2
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SHRINK dtypes.i32 [12, 3, 14]
16 Ops.LOAD dtypes.i32 [15]
17 Ops.INDEX dtypes.i32 [16, 3]
18 Ops.CMPLT dtypes.bool [17, 3]
19 Ops.CAST dtypes.u32 [17] dtypes.u32
20 Ops.CONST dtypes.weakint [] 9
21 Ops.CAST dtypes.u32 [20] dtypes.u32
22 Ops.ADD dtypes.u32 [19, 21]
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.WHERE dtypes.i32 [18, 23, 17]
25 Ops.CMPLT dtypes.bool [10, 24]
26 Ops.CAST dtypes.i32 [20] dtypes.i32
27 Ops.CMPLT dtypes.bool [24, 26]
28 Ops.AND dtypes.bool [25, 27]
29 Ops.PARAM dtypes.i32 [13] ParamArg(slot=2, dtype=dtypes.i32)
30 Ops.SHRINK dtypes.i32 [29, 3, 14]
31 Ops.LOAD dtypes.i32 [30]
32 Ops.INDEX dtypes.i32 [31, 3]
33 Ops.CMPLT dtypes.bool [32, 3]
34 Ops.CAST dtypes.u32 [32] dtypes.u32
35 Ops.CONST dtypes.weakint [] 11
36 Ops.CAST dtypes.u32 [35] dtypes.u32
37 Ops.ADD dtypes.u32 [34, 36]
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.WHERE dtypes.i32 [33, 38, 32]
40 Ops.CMPLT dtypes.bool [10, 39]
41 Ops.CAST dtypes.i32 [35] dtypes.i32
42 Ops.CMPLT dtypes.bool [39, 41]
43 Ops.AND dtypes.bool [40, 42]
44 Ops.AND dtypes.bool [28, 43]
45 Ops.CAST dtypes.u32 [24] dtypes.u32
46 Ops.MUL dtypes.u32 [45, 36]
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.CAST dtypes.u32 [47] dtypes.u32
49 Ops.CAST dtypes.u32 [39] dtypes.u32
50 Ops.ADD dtypes.u32 [48, 49]
51 Ops.CAST dtypes.i32 [50] dtypes.i32
52 Ops.WHERE dtypes.i32 [44, 51, 3]
53 Ops.CMPLT dtypes.bool [52, 3]
54 Ops.CAST dtypes.u32 [52] dtypes.u32
55 Ops.CONST dtypes.weakint [] 99
56 Ops.CAST dtypes.u32 [55] dtypes.u32
57 Ops.ADD dtypes.u32 [54, 56]
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.WHERE dtypes.i32 [53, 58, 52]
60 Ops.TRUNCDIV dtypes.i32 [59, 41]
61 Ops.TRUNCMOD dtypes.i32 [59, 41]
62 Ops.CMPNE dtypes.bool [61, 3]
63 Ops.CMPLT dtypes.bool [59, 3]
64 Ops.AND dtypes.bool [62, 63]
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.SUB dtypes.i32 [60, 65]
67 Ops.CAST dtypes.u32 [66] dtypes.u32
68 Ops.CONST dtypes.weakint [] 1320
69 Ops.CAST dtypes.u32 [68] dtypes.u32
70 Ops.MUL dtypes.u32 [67, 69]
71 Ops.CAST dtypes.i32 [70] dtypes.i32
72 Ops.CAST dtypes.u32 [71] dtypes.u32
73 Ops.WHERE dtypes.i32 [64, 41, 3]
74 Ops.ADD dtypes.i32 [61, 73]
75 Ops.CONST dtypes.weakint [] 12
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.MUL dtypes.i32 [74, 76]
78 Ops.CAST dtypes.u32 [77] dtypes.u32
79 Ops.ADD dtypes.u32 [72, 78]
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.CAST dtypes.u32 [80] dtypes.u32
82 Ops.CONST dtypes.weakint [] 12146
83 Ops.CAST dtypes.u32 [82] dtypes.u32
84 Ops.ADD dtypes.u32 [81, 83]
85 Ops.CAST dtypes.i32 [84] dtypes.i32
86 Ops.INDEX dtypes.f32 [8, 85]
87 Ops.CONST dtypes.weakfloat [] 0.0
88 Ops.CAST dtypes.f32 [87] dtypes.f32
89 Ops.AND dtypes.bool [25, 40]
90 Ops.AND dtypes.bool [89, 27]
91 Ops.AND dtypes.bool [90, 42]
92 Ops.CMPLT dtypes.bool [10, 59]
93 Ops.AND dtypes.bool [91, 92]
94 Ops.CAST dtypes.i32 [55] dtypes.i32
95 Ops.CMPLT dtypes.bool [59, 94]
96 Ops.AND dtypes.bool [93, 95]
97 Ops.LOAD dtypes.f32 [86, 88, 96]
98 Ops.CONST dtypes.weakint [] 1
99 Ops.CAST dtypes.i32 [98] dtypes.i32
100 Ops.INDEX dtypes.i32 [31, 99]
101 Ops.CMPLT dtypes.bool [100, 3]
102 Ops.CAST dtypes.u32 [100] dtypes.u32
103 Ops.ADD dtypes.u32 [102, 36]
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.WHERE dtypes.i32 [101, 104, 100]
106 Ops.CMPLT dtypes.bool [10, 105]
107 Ops.CMPLT dtypes.bool [105, 41]
108 Ops.AND dtypes.bool [106, 107]
109 Ops.AND dtypes.bool [28, 108]
110 Ops.CAST dtypes.u32 [105] dtypes.u32
111 Ops.ADD dtypes.u32 [48, 110]
112 Ops.CAST dtypes.i32 [111] dtypes.i32
113 Ops.WHERE dtypes.i32 [109, 112, 3]
114 Ops.CMPLT dtypes.bool [113, 3]
115 Ops.CAST dtypes.u32 [113] dtypes.u32
116 Ops.ADD dtypes.u32 [115, 56]
117 Ops.CAST dtypes.i32 [116] dtypes.i32
118 Ops.WHERE dtypes.i32 [114, 117, 113]
119 Ops.TRUNCDIV dtypes.i32 [118, 41]
120 Ops.TRUNCMOD dtypes.i32 [118, 41]
121 Ops.CMPNE dtypes.bool [120, 3]
122 Ops.CMPLT dtypes.bool [118, 3]
123 Ops.AND dtypes.bool [121, 122]
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.SUB dtypes.i32 [119, 124]
126 Ops.CAST dtypes.u32 [125] dtypes.u32
127 Ops.MUL dtypes.u32 [126, 69]
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.CAST dtypes.u32 [128] dtypes.u32
130 Ops.WHERE dtypes.i32 [123, 41, 3]
131 Ops.ADD dtypes.i32 [120, 130]
132 Ops.MUL dtypes.i32 [131, 76]
133 Ops.CAST dtypes.u32 [132] dtypes.u32
134 Ops.ADD dtypes.u32 [129, 133]
135 Ops.CAST dtypes.i32 [134] dtypes.i32
136 Ops.CAST dtypes.u32 [135] dtypes.u32
137 Ops.ADD dtypes.u32 [136, 83]
138 Ops.CAST dtypes.i32 [137] dtypes.i32
139 Ops.INDEX dtypes.f32 [8, 138]
140 Ops.AND dtypes.bool [25, 106]
141 Ops.AND dtypes.bool [140, 27]
142 Ops.AND dtypes.bool [141, 107]
143 Ops.CMPLT dtypes.bool [10, 118]
144 Ops.AND dtypes.bool [142, 143]
145 Ops.CMPLT dtypes.bool [118, 94]
146 Ops.AND dtypes.bool [144, 145]
147 Ops.LOAD dtypes.f32 [139, 88, 146]
148 Ops.INDEX dtypes.i32 [16, 99]
149 Ops.CMPLT dtypes.bool [148, 3]
150 Ops.CAST dtypes.u32 [148] dtypes.u32
151 Ops.ADD dtypes.u32 [150, 21]
152 Ops.CAST dtypes.i32 [151] dtypes.i32
153 Ops.WHERE dtypes.i32 [149, 152, 148]
154 Ops.CMPLT dtypes.bool [10, 153]
155 Ops.CMPLT dtypes.bool [153, 26]
156 Ops.AND dtypes.bool [154, 155]
157 Ops.AND dtypes.bool [156, 43]
158 Ops.CAST dtypes.u32 [153] dtypes.u32
159 Ops.MUL dtypes.u32 [158, 36]
160 Ops.CAST dtypes.i32 [159] dtypes.i32
161 Ops.CAST dtypes.u32 [160] dtypes.u32
162 Ops.ADD dtypes.u32 [161, 49]
163 Ops.CAST dtypes.i32 [162] dtypes.i32
164 Ops.WHERE dtypes.i32 [157, 163, 3]
165 Ops.CMPLT dtypes.bool [164, 3]
166 Ops.CAST dtypes.u32 [164] dtypes.u32
167 Ops.ADD dtypes.u32 [166, 56]
168 Ops.CAST dtypes.i32 [167] dtypes.i32
169 Ops.WHERE dtypes.i32 [165, 168, 164]
170 Ops.TRUNCDIV dtypes.i32 [169, 41]
171 Ops.TRUNCMOD dtypes.i32 [169, 41]
172 Ops.CMPNE dtypes.bool [171, 3]
173 Ops.CMPLT dtypes.bool [169, 3]
174 Ops.AND dtypes.bool [172, 173]
175 Ops.CAST dtypes.i32 [174] dtypes.i32
176 Ops.SUB dtypes.i32 [170, 175]
177 Ops.CAST dtypes.u32 [176] dtypes.u32
178 Ops.MUL dtypes.u32 [177, 69]
179 Ops.CAST dtypes.i32 [178] dtypes.i32
180 Ops.CAST dtypes.u32 [179] dtypes.u32
181 Ops.WHERE dtypes.i32 [174, 41, 3]
182 Ops.ADD dtypes.i32 [171, 181]
183 Ops.MUL dtypes.i32 [182, 76]
184 Ops.CAST dtypes.u32 [183] dtypes.u32
185 Ops.ADD dtypes.u32 [180, 184]
186 Ops.CAST dtypes.i32 [185] dtypes.i32
187 Ops.CAST dtypes.u32 [186] dtypes.u32
188 Ops.ADD dtypes.u32 [187, 83]
189 Ops.CAST dtypes.i32 [188] dtypes.i32
190 Ops.INDEX dtypes.f32 [8, 189]
191 Ops.AND dtypes.bool [154, 40]
192 Ops.AND dtypes.bool [191, 155]
193 Ops.AND dtypes.bool [192, 42]
194 Ops.CMPLT dtypes.bool [10, 169]
195 Ops.AND dtypes.bool [193, 194]
196 Ops.CMPLT dtypes.bool [169, 94]
197 Ops.AND dtypes.bool [195, 196]
198 Ops.LOAD dtypes.f32 [190, 88, 197]
199 Ops.AND dtypes.bool [156, 108]
200 Ops.ADD dtypes.u32 [161, 110]
201 Ops.CAST dtypes.i32 [200] dtypes.i32
202 Ops.WHERE dtypes.i32 [199, 201, 3]
203 Ops.CMPLT dtypes.bool [202, 3]
204 Ops.CAST dtypes.u32 [202] dtypes.u32
205 Ops.ADD dtypes.u32 [204, 56]
206 Ops.CAST dtypes.i32 [205] dtypes.i32
207 Ops.WHERE dtypes.i32 [203, 206, 202]
208 Ops.TRUNCDIV dtypes.i32 [207, 41]
209 Ops.TRUNCMOD dtypes.i32 [207, 41]
210 Ops.CMPNE dtypes.bool [209, 3]
211 Ops.CMPLT dtypes.bool [207, 3]
212 Ops.AND dtypes.bool [210, 211]
213 Ops.CAST dtypes.i32 [212] dtypes.i32
214 Ops.SUB dtypes.i32 [208, 213]
215 Ops.CAST dtypes.u32 [214] dtypes.u32
216 Ops.MUL dtypes.u32 [215, 69]
217 Ops.CAST dtypes.i32 [216] dtypes.i32
218 Ops.CAST dtypes.u32 [217] dtypes.u32
219 Ops.WHERE dtypes.i32 [212, 41, 3]
220 Ops.ADD dtypes.i32 [209, 219]
221 Ops.MUL dtypes.i32 [220, 76]
222 Ops.CAST dtypes.u32 [221] dtypes.u32
223 Ops.ADD dtypes.u32 [218, 222]
224 Ops.CAST dtypes.i32 [223] dtypes.i32
225 Ops.CAST dtypes.u32 [224] dtypes.u32
226 Ops.ADD dtypes.u32 [225, 83]
227 Ops.CAST dtypes.i32 [226] dtypes.i32
228 Ops.INDEX dtypes.f32 [8, 227]
229 Ops.AND dtypes.bool [154, 106]
230 Ops.AND dtypes.bool [229, 155]
231 Ops.AND dtypes.bool [230, 107]
232 Ops.CMPLT dtypes.bool [10, 207]
233 Ops.AND dtypes.bool [231, 232]
234 Ops.CMPLT dtypes.bool [207, 94]
235 Ops.AND dtypes.bool [233, 234]
236 Ops.LOAD dtypes.f32 [228, 88, 235]
237 Ops.STACK dtypes.f32 [97, 147, 198, 236]
238 Ops.STORE dtypes.void [6, 237]
239 Ops.SHRINK dtypes.f32 [1, 5, 14]
240 Ops.INDEX dtypes.i32 [12, 14]
241 Ops.LOAD dtypes.i32 [240]
242 Ops.CMPLT dtypes.bool [241, 3]
243 Ops.CAST dtypes.u32 [241] dtypes.u32
244 Ops.ADD dtypes.u32 [243, 21]
245 Ops.CAST dtypes.i32 [244] dtypes.i32
246 Ops.WHERE dtypes.i32 [242, 245, 241]
247 Ops.CMPLT dtypes.bool [10, 246]
248 Ops.CMPLT dtypes.bool [246, 26]
249 Ops.AND dtypes.bool [247, 248]
250 Ops.AND dtypes.bool [249, 43]
251 Ops.CAST dtypes.u32 [246] dtypes.u32
252 Ops.MUL dtypes.u32 [251, 36]
253 Ops.CAST dtypes.i32 [252] dtypes.i32
254 Ops.CAST dtypes.u32 [253] dtypes.u32
255 Ops.ADD dtypes.u32 [254, 49]
256 Ops.CAST dtypes.i32 [255] dtypes.i32
257 Ops.WHERE dtypes.i32 [250, 256, 3]
258 Ops.CMPLT dtypes.bool [257, 3]
259 Ops.CAST dtypes.u32 [257] dtypes.u32
260 Ops.ADD dtypes.u32 [259, 56]
261 Ops.CAST dtypes.i32 [260] dtypes.i32
262 Ops.WHERE dtypes.i32 [258, 261, 257]
263 Ops.TRUNCDIV dtypes.i32 [262, 41]
264 Ops.TRUNCMOD dtypes.i32 [262, 41]
265 Ops.CMPNE dtypes.bool [264, 3]
266 Ops.CMPLT dtypes.bool [262, 3]
267 Ops.AND dtypes.bool [265, 266]
268 Ops.CAST dtypes.i32 [267] dtypes.i32
269 Ops.SUB dtypes.i32 [263, 268]
270 Ops.CAST dtypes.u32 [269] dtypes.u32
271 Ops.MUL dtypes.u32 [270, 69]
272 Ops.CAST dtypes.i32 [271] dtypes.i32
273 Ops.CAST dtypes.u32 [272] dtypes.u32
274 Ops.WHERE dtypes.i32 [267, 41, 3]
275 Ops.ADD dtypes.i32 [264, 274]
276 Ops.MUL dtypes.i32 [275, 76]
277 Ops.CAST dtypes.u32 [276] dtypes.u32
278 Ops.ADD dtypes.u32 [273, 277]
279 Ops.CAST dtypes.i32 [278] dtypes.i32
280 Ops.CAST dtypes.u32 [279] dtypes.u32
281 Ops.ADD dtypes.u32 [280, 83]
282 Ops.CAST dtypes.i32 [281] dtypes.i32
283 Ops.INDEX dtypes.f32 [8, 282]
284 Ops.AND dtypes.bool [247, 40]
285 Ops.AND dtypes.bool [284, 248]
286 Ops.AND dtypes.bool [285, 42]
287 Ops.CMPLT dtypes.bool [10, 262]
288 Ops.AND dtypes.bool [286, 287]
289 Ops.CMPLT dtypes.bool [262, 94]
290 Ops.AND dtypes.bool [288, 289]
291 Ops.LOAD dtypes.f32 [283, 88, 290]
292 Ops.AND dtypes.bool [249, 108]
293 Ops.ADD dtypes.u32 [254, 110]
294 Ops.CAST dtypes.i32 [293] dtypes.i32
295 Ops.WHERE dtypes.i32 [292, 294, 3]
296 Ops.CMPLT dtypes.bool [295, 3]
297 Ops.CAST dtypes.u32 [295] dtypes.u32
298 Ops.ADD dtypes.u32 [297, 56]
299 Ops.CAST dtypes.i32 [298] dtypes.i32
300 Ops.WHERE dtypes.i32 [296, 299, 295]
301 Ops.TRUNCDIV dtypes.i32 [300, 41]
302 Ops.TRUNCMOD dtypes.i32 [300, 41]
303 Ops.CMPNE dtypes.bool [302, 3]
304 Ops.CMPLT dtypes.bool [300, 3]
305 Ops.AND dtypes.bool [303, 304]
306 Ops.CAST dtypes.i32 [305] dtypes.i32
307 Ops.SUB dtypes.i32 [301, 306]
308 Ops.CAST dtypes.u32 [307] dtypes.u32
309 Ops.MUL dtypes.u32 [308, 69]
310 Ops.CAST dtypes.i32 [309] dtypes.i32
311 Ops.CAST dtypes.u32 [310] dtypes.u32
312 Ops.WHERE dtypes.i32 [305, 41, 3]
313 Ops.ADD dtypes.i32 [302, 312]
314 Ops.MUL dtypes.i32 [313, 76]
315 Ops.CAST dtypes.u32 [314] dtypes.u32
316 Ops.ADD dtypes.u32 [311, 315]
317 Ops.CAST dtypes.i32 [316] dtypes.i32
318 Ops.CAST dtypes.u32 [317] dtypes.u32
319 Ops.ADD dtypes.u32 [318, 83]
320 Ops.CAST dtypes.i32 [319] dtypes.i32
321 Ops.INDEX dtypes.f32 [8, 320]
322 Ops.AND dtypes.bool [247, 106]
323 Ops.AND dtypes.bool [322, 248]
324 Ops.AND dtypes.bool [323, 107]
325 Ops.CMPLT dtypes.bool [10, 300]
326 Ops.AND dtypes.bool [324, 325]
327 Ops.CMPLT dtypes.bool [300, 94]
328 Ops.AND dtypes.bool [326, 327]
329 Ops.LOAD dtypes.f32 [321, 88, 328]
330 Ops.STACK dtypes.f32 [291, 329]
331 Ops.STORE dtypes.void [239, 330]
332 Ops.SINK dtypes.void [238, 238, 238, 238, 331, 331] KernelInfo(name="E_2_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST))), optimized=True)
333 Ops.SINK dtypes.void [238, 238, 238, 238, 331, 331] KernelInfo(name="E_2_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=42, lds=68, mem=68), optimized=True)
334 Ops.LINEAR dtypes.void [0, 1, 11, 12, 13, 29, 7, 8, 2, 3, 14, 15, 16, 30, 31, 9, 10, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 4, 5, 6, 237, 239, 330, 238, 331, 333]
335 Ops.SOURCE dtypes.void [] "typedef int int2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) int2 make_int2(int x, int y) { return { x, y }; }\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\ntypedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) E_2_3(float* data0_6, int* data1_3, int* data2_2, float* data3_95040) {\n  int2 val0 = (*((int2*)((data1_3+0))));\n  int2 val1 = (*((int2*)((data2_2+0))));\n  int alu0 = ((val0.x<0)?((int)((((unsigned int)(val0.x))+9u))):val0.x);\n  bool alu1 = (-1<alu0);\n  bool alu2 = (alu0<9);\n  bool alu3 = (alu1&alu2);\n  int alu4 = ((val1.x<0)?((int)((((unsigned int)(val1.x))+11u))):val1.x);\n  bool alu5 = (-1<alu4);\n  bool alu6 = (alu4<11);\n  bool alu7 = (alu5&alu6);\n  unsigned int cast0 = ((unsigned int)(((int)((((unsigned int)(alu0))*11u)))));\n  unsigned int cast1 = ((unsigned int)(alu4));\n  int alu8 = ((alu3&alu7)?((int)((cast0+cast1))):0);\n  int alu9 = ((alu8<0)?((int)((((unsigned int)(alu8))+99u))):alu8);\n  int alu10 = (alu9%11);\n  bool alu11 = ((alu10!=0)&(alu9<0));\n  int alu12 = (alu11?11:0);\n  float val2 = ((alu1&alu5&alu2&alu6&(-1<alu9)&(alu9<99))?*(data3_95040+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu9/11)-((int)(alu11)))))*1320u)))))+((unsigned int)(((alu10+alu12)*12))))))))+12146u)))):0.0f);\n  int alu13 = ((val1.y<0)?((int)((((unsigned int)(val1.y))+11u))):val1.y);\n  bool alu14 = (-1<alu13);\n  bool alu15 = (alu13<11);\n  bool alu16 = (alu14&alu15);\n  unsigned int cast2 = ((unsigned int)(alu13));\n  int alu17 = ((alu3&alu16)?((int)((cast0+cast2))):0);\n  int alu18 = ((alu17<0)?((int)((((unsigned int)(alu17))+99u))):alu17);\n  int alu19 = (alu18%11);\n  bool alu20 = ((alu19!=0)&(alu18<0));\n  int alu21 = (alu20?11:0);\n  float val3 = ((alu1&alu14&alu2&alu15&(-1<alu18)&(alu18<99))?*(data3_95040+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu18/11)-((int)(alu20)))))*1320u)))))+((unsigned int)(((alu19+alu21)*12))))))))+12146u)))):0.0f);\n  int alu22 = ((val0.y<0)?((int)((((unsigned int)(val0.y))+9u))):val0.y);\n  bool alu23 = (-1<alu22);\n  bool alu24 = (alu22<9);\n  bool alu25 = (alu23&alu24);\n  unsigned int cast3 = ((unsigned int)(((int)((((unsigned int)(alu22))*11u)))));\n  int alu26 = ((alu25&alu7)?((int)((cast3+cast1))):0);\n  int alu27 = ((alu26<0)?((int)((((unsigned int)(alu26))+99u))):alu26);\n  int alu28 = (alu27%11);\n  bool alu29 = ((alu28!=0)&(alu27<0));\n  int alu30 = (alu29?11:0);\n  float val4 = ((alu23&alu5&alu24&alu6&(-1<alu27)&(alu27<99))?*(data3_95040+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu27/11)-((int)(alu29)))))*1320u)))))+((unsigned int)(((alu28+alu30)*12))))))))+12146u)))):0.0f);\n  int alu31 = ((alu25&alu16)?((int)((cast3+cast2))):0);\n  int alu32 = ((alu31<0)?((int)((((unsigned int)(alu31))+99u))):alu31);\n  int alu33 = (alu32%11);\n  bool alu34 = ((alu33!=0)&(alu32<0));\n  int alu35 = (alu34?11:0);\n  float val5 = ((alu23&alu14&alu24&alu15&(-1<alu32)&(alu32<99))?*(data3_95040+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu32/11)-((int)(alu34)))))*1320u)))))+((unsigned int)(((alu33+alu35)*12))))))))+12146u)))):0.0f);\n  int val6 = (*(data1_3+2));\n  int alu36 = ((val6<0)?((int)((((unsigned int)(val6))+9u))):val6);\n  bool alu37 = (-1<alu36);\n  bool alu38 = (alu36<9);\n  bool alu39 = (alu37&alu38);\n  unsigned int cast4 = ((unsigned int)(((int)((((unsigned int)(alu36))*11u)))));\n  int alu40 = ((alu39&alu7)?((int)((cast4+cast1))):0);\n  int alu41 = ((alu40<0)?((int)((((unsigned int)(alu40))+99u))):alu40);\n  int alu42 = (alu41%11);\n  bool alu43 = ((alu42!=0)&(alu41<0));\n  int alu44 = (alu43?11:0);\n  float val7 = ((alu37&alu5&alu38&alu6&(-1<alu41)&(alu41<99))?*(data3_95040+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu41/11)-((int)(alu43)))))*1320u)))))+((unsigned int)(((alu42+alu44)*12))))))))+12146u)))):0.0f);\n  int alu45 = ((alu39&alu16)?((int)((cast4+cast2))):0);\n  int alu46 = ((alu45<0)?((int)((((unsigned int)(alu45))+99u))):alu45);\n  int alu47 = (alu46%11);\n  bool alu48 = ((alu47!=0)&(alu46<0));\n  int alu49 = (alu48?11:0);\n  float val8 = ((alu37&alu14&alu38&alu15&(-1<alu46)&(alu46<99))?*(data3_95040+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu46/11)-((int)(alu48)))))*1320u)))))+((unsigned int)(((alu47+alu49)*12))))))))+12146u)))):0.0f);\n  *((float4*)((data0_6+0))) = make_float4(val2,val3,val4,val5);\n  *((float2*)((data0_6+4))) = make_float2(val7,val8);\n}"
336 Ops.PROGRAM dtypes.void [333, 334, 335] ProgramInfo(params=(%1, %12, %29, %8), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
337 Ops.SINK dtypes.void [332, 336]

