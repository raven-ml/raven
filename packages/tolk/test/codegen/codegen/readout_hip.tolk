# tolk D89 D480 D563 D735 golden=4b57daf048806656062ce809cf412504
0 Ops.CONST dtypes.weakint [] 768
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx1"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.SPECIAL dtypes.i32 [3] "gidx0"
7 Ops.CONST dtypes.weakint [] 4
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SHL dtypes.i32 [6, 8]
10 Ops.SPECIAL dtypes.i32 [3] "lidx0"
11 Ops.ADD dtypes.i32 [9, 10]
12 Ops.CONST dtypes.weakint [] 3
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SPECIAL dtypes.i32 [13] "gidx1"
15 Ops.CONST dtypes.weakint [] 8
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.SHL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [11, 17]
19 Ops.INDEX dtypes.f32 [5, 18]
20 Ops.CONST dtypes.weakint [] 1
21 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
22 Ops.CONST dtypes.weakint [] 0
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.CMPEQ dtypes.bool [4, 23]
25 Ops.CAST dtypes.i32 [20] dtypes.i32
26 Ops.WHERE dtypes.i32 [24, 25, 23]
27 Ops.CONST dtypes.weakint [] 256
28 Ops.BUFFER dtypes.f32 [27] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
29 Ops.SHL dtypes.i32 [10, 8]
30 Ops.ADD dtypes.i32 [29, 4]
31 Ops.INDEX dtypes.f32 [28, 30]
32 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
33 Ops.AFTER dtypes.f32 [32, 4, 14, 6, 10]
34 Ops.INDEX dtypes.f32 [33, 23]
35 Ops.CONST dtypes.weakfloat [] 0.0
36 Ops.CAST dtypes.f32 [35] dtypes.f32
37 Ops.STORE dtypes.void [34, 36]
38 Ops.RANGE dtypes.i32 [3] (AxisType.WEAK, 0)
39 Ops.AFTER dtypes.f32 [32, 37, 38]
40 Ops.INDEX dtypes.f32 [39, 23]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
43 Ops.AFTER dtypes.f32 [42, 4, 38, 14, 6, 10]
44 Ops.INDEX dtypes.f32 [43, 23]
45 Ops.STORE dtypes.void [44, 36]
46 Ops.AFTER dtypes.i32 [8, 38]
47 Ops.RANGE dtypes.i32 [46] (AxisType.WEAK, 0, 256)
48 Ops.AFTER dtypes.i32 [8, 47]
49 Ops.RANGE dtypes.i32 [48] (AxisType.WEAK, 1)
50 Ops.AFTER dtypes.f32 [42, 45, 49, 47]
51 Ops.INDEX dtypes.f32 [50, 23]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CONST dtypes.weakint [] 196608
54 Ops.PARAM dtypes.f32 [53] ParamArg(slot=1, dtype=dtypes.f32)
55 Ops.CONST dtypes.weakint [] 192
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.MUL dtypes.i32 [38, 56]
58 Ops.CONST dtypes.weakint [] 48
59 Ops.CAST dtypes.i32 [58] dtypes.i32
60 Ops.MUL dtypes.i32 [47, 59]
61 Ops.ADD dtypes.i32 [57, 60]
62 Ops.MUL dtypes.i32 [4, 13]
63 Ops.ADD dtypes.i32 [61, 62]
64 Ops.ADD dtypes.i32 [63, 14]
65 Ops.CONST dtypes.weakint [] 49152
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.MUL dtypes.i32 [49, 66]
68 Ops.ADD dtypes.i32 [64, 67]
69 Ops.INDEX dtypes.f32 [54, 68]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.CONST dtypes.weakint [] 16777216
72 Ops.PARAM dtypes.f32 [71] ParamArg(slot=2, dtype=dtypes.f32)
73 Ops.CONST dtypes.weakint [] 12
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.SHL dtypes.i32 [49, 74]
76 Ops.ADD dtypes.i32 [11, 75]
77 Ops.CONST dtypes.weakint [] 20
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.SHL dtypes.i32 [38, 78]
80 Ops.CONST dtypes.weakint [] 18
81 Ops.CAST dtypes.i32 [80] dtypes.i32
82 Ops.SHL dtypes.i32 [47, 81]
83 Ops.ADD dtypes.i32 [79, 82]
84 Ops.CONST dtypes.weakint [] 14
85 Ops.CAST dtypes.i32 [84] dtypes.i32
86 Ops.SHL dtypes.i32 [4, 85]
87 Ops.ADD dtypes.i32 [83, 86]
88 Ops.ADD dtypes.i32 [76, 87]
89 Ops.INDEX dtypes.f32 [72, 88]
90 Ops.LOAD dtypes.f32 [89]
91 Ops.ADD dtypes.f32 [70, 90]
92 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
93 Ops.CAST dtypes.f32 [92] dtypes.f32
94 Ops.MUL dtypes.f32 [91, 93]
95 Ops.EXP2 dtypes.f32 [94]
96 Ops.CONST dtypes.weakint [] 3072
97 Ops.CAST dtypes.i32 [96] dtypes.i32
98 Ops.ADD dtypes.i32 [68, 97]
99 Ops.INDEX dtypes.f32 [54, 98]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.CAST dtypes.i32 [27] dtypes.i32
102 Ops.ADD dtypes.i32 [88, 101]
103 Ops.INDEX dtypes.f32 [72, 102]
104 Ops.LOAD dtypes.f32 [103]
105 Ops.ADD dtypes.f32 [100, 104]
106 Ops.MUL dtypes.f32 [105, 93]
107 Ops.EXP2 dtypes.f32 [106]
108 Ops.ADD dtypes.f32 [95, 107]
109 Ops.CONST dtypes.weakint [] 6144
110 Ops.CAST dtypes.i32 [109] dtypes.i32
111 Ops.ADD dtypes.i32 [68, 110]
112 Ops.INDEX dtypes.f32 [54, 111]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.CONST dtypes.weakint [] 512
115 Ops.CAST dtypes.i32 [114] dtypes.i32
116 Ops.ADD dtypes.i32 [88, 115]
117 Ops.INDEX dtypes.f32 [72, 116]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.ADD dtypes.f32 [113, 118]
120 Ops.MUL dtypes.f32 [119, 93]
121 Ops.EXP2 dtypes.f32 [120]
122 Ops.ADD dtypes.f32 [108, 121]
123 Ops.CONST dtypes.weakint [] 9216
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.ADD dtypes.i32 [68, 124]
126 Ops.INDEX dtypes.f32 [54, 125]
127 Ops.LOAD dtypes.f32 [126]
128 Ops.CAST dtypes.i32 [0] dtypes.i32
129 Ops.ADD dtypes.i32 [88, 128]
130 Ops.INDEX dtypes.f32 [72, 129]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.ADD dtypes.f32 [127, 131]
133 Ops.MUL dtypes.f32 [132, 93]
134 Ops.EXP2 dtypes.f32 [133]
135 Ops.ADD dtypes.f32 [122, 134]
136 Ops.CONST dtypes.weakint [] 12288
137 Ops.CAST dtypes.i32 [136] dtypes.i32
138 Ops.ADD dtypes.i32 [68, 137]
139 Ops.INDEX dtypes.f32 [54, 138]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.CONST dtypes.weakint [] 1024
142 Ops.CAST dtypes.i32 [141] dtypes.i32
143 Ops.ADD dtypes.i32 [88, 142]
144 Ops.INDEX dtypes.f32 [72, 143]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.ADD dtypes.f32 [140, 145]
147 Ops.MUL dtypes.f32 [146, 93]
148 Ops.EXP2 dtypes.f32 [147]
149 Ops.ADD dtypes.f32 [135, 148]
150 Ops.CONST dtypes.weakint [] 15360
151 Ops.CAST dtypes.i32 [150] dtypes.i32
152 Ops.ADD dtypes.i32 [68, 151]
153 Ops.INDEX dtypes.f32 [54, 152]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.CONST dtypes.weakint [] 1280
156 Ops.CAST dtypes.i32 [155] dtypes.i32
157 Ops.ADD dtypes.i32 [88, 156]
158 Ops.INDEX dtypes.f32 [72, 157]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.ADD dtypes.f32 [154, 159]
161 Ops.MUL dtypes.f32 [160, 93]
162 Ops.EXP2 dtypes.f32 [161]
163 Ops.ADD dtypes.f32 [149, 162]
164 Ops.CONST dtypes.weakint [] 18432
165 Ops.CAST dtypes.i32 [164] dtypes.i32
166 Ops.ADD dtypes.i32 [68, 165]
167 Ops.INDEX dtypes.f32 [54, 166]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.CONST dtypes.weakint [] 1536
170 Ops.CAST dtypes.i32 [169] dtypes.i32
171 Ops.ADD dtypes.i32 [88, 170]
172 Ops.INDEX dtypes.f32 [72, 171]
173 Ops.LOAD dtypes.f32 [172]
174 Ops.ADD dtypes.f32 [168, 173]
175 Ops.MUL dtypes.f32 [174, 93]
176 Ops.EXP2 dtypes.f32 [175]
177 Ops.ADD dtypes.f32 [163, 176]
178 Ops.CONST dtypes.weakint [] 21504
179 Ops.CAST dtypes.i32 [178] dtypes.i32
180 Ops.ADD dtypes.i32 [68, 179]
181 Ops.INDEX dtypes.f32 [54, 180]
182 Ops.LOAD dtypes.f32 [181]
183 Ops.CONST dtypes.weakint [] 1792
184 Ops.CAST dtypes.i32 [183] dtypes.i32
185 Ops.ADD dtypes.i32 [88, 184]
186 Ops.INDEX dtypes.f32 [72, 185]
187 Ops.LOAD dtypes.f32 [186]
188 Ops.ADD dtypes.f32 [182, 187]
189 Ops.MUL dtypes.f32 [188, 93]
190 Ops.EXP2 dtypes.f32 [189]
191 Ops.ADD dtypes.f32 [177, 190]
192 Ops.CONST dtypes.weakint [] 24576
193 Ops.CAST dtypes.i32 [192] dtypes.i32
194 Ops.ADD dtypes.i32 [68, 193]
195 Ops.INDEX dtypes.f32 [54, 194]
196 Ops.LOAD dtypes.f32 [195]
197 Ops.CONST dtypes.weakint [] 2048
198 Ops.CAST dtypes.i32 [197] dtypes.i32
199 Ops.ADD dtypes.i32 [88, 198]
200 Ops.INDEX dtypes.f32 [72, 199]
201 Ops.LOAD dtypes.f32 [200]
202 Ops.ADD dtypes.f32 [196, 201]
203 Ops.MUL dtypes.f32 [202, 93]
204 Ops.EXP2 dtypes.f32 [203]
205 Ops.ADD dtypes.f32 [191, 204]
206 Ops.CONST dtypes.weakint [] 27648
207 Ops.CAST dtypes.i32 [206] dtypes.i32
208 Ops.ADD dtypes.i32 [68, 207]
209 Ops.INDEX dtypes.f32 [54, 208]
210 Ops.LOAD dtypes.f32 [209]
211 Ops.CONST dtypes.weakint [] 2304
212 Ops.CAST dtypes.i32 [211] dtypes.i32
213 Ops.ADD dtypes.i32 [88, 212]
214 Ops.INDEX dtypes.f32 [72, 213]
215 Ops.LOAD dtypes.f32 [214]
216 Ops.ADD dtypes.f32 [210, 215]
217 Ops.MUL dtypes.f32 [216, 93]
218 Ops.EXP2 dtypes.f32 [217]
219 Ops.ADD dtypes.f32 [205, 218]
220 Ops.CONST dtypes.weakint [] 30720
221 Ops.CAST dtypes.i32 [220] dtypes.i32
222 Ops.ADD dtypes.i32 [68, 221]
223 Ops.INDEX dtypes.f32 [54, 222]
224 Ops.LOAD dtypes.f32 [223]
225 Ops.CONST dtypes.weakint [] 2560
226 Ops.CAST dtypes.i32 [225] dtypes.i32
227 Ops.ADD dtypes.i32 [88, 226]
228 Ops.INDEX dtypes.f32 [72, 227]
229 Ops.LOAD dtypes.f32 [228]
230 Ops.ADD dtypes.f32 [224, 229]
231 Ops.MUL dtypes.f32 [230, 93]
232 Ops.EXP2 dtypes.f32 [231]
233 Ops.ADD dtypes.f32 [219, 232]
234 Ops.CONST dtypes.weakint [] 33792
235 Ops.CAST dtypes.i32 [234] dtypes.i32
236 Ops.ADD dtypes.i32 [68, 235]
237 Ops.INDEX dtypes.f32 [54, 236]
238 Ops.LOAD dtypes.f32 [237]
239 Ops.CONST dtypes.weakint [] 2816
240 Ops.CAST dtypes.i32 [239] dtypes.i32
241 Ops.ADD dtypes.i32 [88, 240]
242 Ops.INDEX dtypes.f32 [72, 241]
243 Ops.LOAD dtypes.f32 [242]
244 Ops.ADD dtypes.f32 [238, 243]
245 Ops.MUL dtypes.f32 [244, 93]
246 Ops.EXP2 dtypes.f32 [245]
247 Ops.ADD dtypes.f32 [233, 246]
248 Ops.CONST dtypes.weakint [] 36864
249 Ops.CAST dtypes.i32 [248] dtypes.i32
250 Ops.ADD dtypes.i32 [68, 249]
251 Ops.INDEX dtypes.f32 [54, 250]
252 Ops.LOAD dtypes.f32 [251]
253 Ops.ADD dtypes.i32 [88, 97]
254 Ops.INDEX dtypes.f32 [72, 253]
255 Ops.LOAD dtypes.f32 [254]
256 Ops.ADD dtypes.f32 [252, 255]
257 Ops.MUL dtypes.f32 [256, 93]
258 Ops.EXP2 dtypes.f32 [257]
259 Ops.ADD dtypes.f32 [247, 258]
260 Ops.CONST dtypes.weakint [] 39936
261 Ops.CAST dtypes.i32 [260] dtypes.i32
262 Ops.ADD dtypes.i32 [68, 261]
263 Ops.INDEX dtypes.f32 [54, 262]
264 Ops.LOAD dtypes.f32 [263]
265 Ops.CONST dtypes.weakint [] 3328
266 Ops.CAST dtypes.i32 [265] dtypes.i32
267 Ops.ADD dtypes.i32 [88, 266]
268 Ops.INDEX dtypes.f32 [72, 267]
269 Ops.LOAD dtypes.f32 [268]
270 Ops.ADD dtypes.f32 [264, 269]
271 Ops.MUL dtypes.f32 [270, 93]
272 Ops.EXP2 dtypes.f32 [271]
273 Ops.ADD dtypes.f32 [259, 272]
274 Ops.CONST dtypes.weakint [] 43008
275 Ops.CAST dtypes.i32 [274] dtypes.i32
276 Ops.ADD dtypes.i32 [68, 275]
277 Ops.INDEX dtypes.f32 [54, 276]
278 Ops.LOAD dtypes.f32 [277]
279 Ops.CONST dtypes.weakint [] 3584
280 Ops.CAST dtypes.i32 [279] dtypes.i32
281 Ops.ADD dtypes.i32 [88, 280]
282 Ops.INDEX dtypes.f32 [72, 281]
283 Ops.LOAD dtypes.f32 [282]
284 Ops.ADD dtypes.f32 [278, 283]
285 Ops.MUL dtypes.f32 [284, 93]
286 Ops.EXP2 dtypes.f32 [285]
287 Ops.ADD dtypes.f32 [273, 286]
288 Ops.CONST dtypes.weakint [] 46080
289 Ops.CAST dtypes.i32 [288] dtypes.i32
290 Ops.ADD dtypes.i32 [68, 289]
291 Ops.INDEX dtypes.f32 [54, 290]
292 Ops.LOAD dtypes.f32 [291]
293 Ops.CONST dtypes.weakint [] 3840
294 Ops.CAST dtypes.i32 [293] dtypes.i32
295 Ops.ADD dtypes.i32 [88, 294]
296 Ops.INDEX dtypes.f32 [72, 295]
297 Ops.LOAD dtypes.f32 [296]
298 Ops.ADD dtypes.f32 [292, 297]
299 Ops.MUL dtypes.f32 [298, 93]
300 Ops.EXP2 dtypes.f32 [299]
301 Ops.ADD dtypes.f32 [287, 300]
302 Ops.ADD dtypes.f32 [52, 301]
303 Ops.STORE dtypes.void [51, 302]
304 Ops.END dtypes.void [303, 49]
305 Ops.END dtypes.void [304, 47]
306 Ops.AFTER dtypes.f32 [42, 305]
307 Ops.INDEX dtypes.f32 [306, 23]
308 Ops.LOAD dtypes.f32 [307]
309 Ops.ADD dtypes.f32 [41, 308]
310 Ops.STORE dtypes.void [40, 309]
311 Ops.END dtypes.void [310, 38]
312 Ops.AFTER dtypes.f32 [32, 311]
313 Ops.INDEX dtypes.f32 [312, 23]
314 Ops.LOAD dtypes.f32 [313]
315 Ops.STORE dtypes.void [31, 314]
316 Ops.BARRIER dtypes.void [315]
317 Ops.AFTER dtypes.i32 [26, 6, 14, 10, 4, 316]
318 Ops.AFTER dtypes.i32 [317, 311]
319 Ops.RANGE dtypes.i32 [318] (AxisType.LOOP, 106)
320 Ops.AFTER dtypes.f32 [21, 14, 6, 10, 319]
321 Ops.INDEX dtypes.f32 [320, 23]
322 Ops.STORE dtypes.void [321, 36]
323 Ops.AFTER dtypes.i32 [3, 319]
324 Ops.AFTER dtypes.i32 [323, 319]
325 Ops.RANGE dtypes.i32 [324] (AxisType.WEAK, 105)
326 Ops.AFTER dtypes.f32 [21, 322, 325]
327 Ops.INDEX dtypes.f32 [326, 23]
328 Ops.LOAD dtypes.f32 [327]
329 Ops.AFTER dtypes.f32 [28, 316]
330 Ops.ADD dtypes.i32 [29, 325]
331 Ops.INDEX dtypes.f32 [329, 330]
332 Ops.LOAD dtypes.f32 [331]
333 Ops.ADD dtypes.f32 [328, 332]
334 Ops.STORE dtypes.void [327, 333]
335 Ops.END dtypes.void [334, 325]
336 Ops.AFTER dtypes.f32 [21, 335]
337 Ops.INDEX dtypes.f32 [336, 23]
338 Ops.LOAD dtypes.f32 [337]
339 Ops.STORE dtypes.void [19, 338]
340 Ops.END dtypes.void [339, 319]
341 Ops.SINK dtypes.void [340] KernelInfo(name="r_3_16_16_16_64_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=5, arg=(16, AxisType.UPCAST))), optimized=True)
342 Ops.IF dtypes.void [24]
343 Ops.ENDIF dtypes.void [342]
344 Ops.SINK dtypes.void [343] KernelInfo(name="r_3_16_16_16_64_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=5, arg=(16, AxisType.UPCAST))), estimates=Estimates(ops=201732096, lds=403537920, mem=67898368), optimized=True)
345 Ops.AFTER dtypes.i32 [23, 342]
346 Ops.AFTER dtypes.f32 [21, 14, 6, 10, 345]
347 Ops.INDEX dtypes.f32 [346, 23]
348 Ops.AFTER dtypes.i32 [3, 345]
349 Ops.AFTER dtypes.i32 [348, 345]
350 Ops.STORE dtypes.void [347, 36]
351 Ops.RANGE dtypes.i32 [349] (AxisType.WEAK, 105)
352 Ops.AFTER dtypes.f32 [21, 350, 351]
353 Ops.INDEX dtypes.f32 [352, 23]
354 Ops.LOAD dtypes.f32 [353]
355 Ops.ADD dtypes.i32 [29, 351]
356 Ops.INDEX dtypes.f32 [329, 355]
357 Ops.LOAD dtypes.f32 [356]
358 Ops.ADD dtypes.f32 [354, 357]
359 Ops.STORE dtypes.void [353, 358]
360 Ops.END dtypes.void [359, 351]
361 Ops.AFTER dtypes.f32 [21, 360]
362 Ops.INDEX dtypes.f32 [361, 23]
363 Ops.LOAD dtypes.f32 [362]
364 Ops.STORE dtypes.void [19, 363]
365 Ops.LINEAR dtypes.void [0, 1, 53, 54, 71, 72, 20, 21, 32, 42, 27, 28, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 22, 23, 33, 34, 35, 36, 55, 56, 58, 59, 62, 65, 66, 73, 74, 77, 78, 80, 81, 84, 85, 86, 92, 93, 96, 97, 101, 109, 110, 114, 115, 123, 124, 128, 136, 137, 141, 142, 150, 151, 155, 156, 164, 165, 169, 170, 178, 179, 183, 184, 192, 193, 197, 198, 206, 207, 211, 212, 220, 221, 225, 226, 234, 235, 239, 240, 248, 249, 260, 261, 265, 266, 274, 275, 279, 280, 288, 289, 293, 294, 37, 38, 43, 44, 46, 57, 79, 45, 47, 48, 60, 61, 63, 64, 82, 83, 87, 49, 50, 51, 52, 67, 68, 69, 70, 75, 76, 88, 89, 90, 98, 99, 100, 102, 103, 104, 111, 112, 113, 116, 117, 118, 125, 126, 127, 129, 130, 131, 138, 139, 140, 143, 144, 145, 152, 153, 154, 157, 158, 159, 166, 167, 168, 171, 172, 173, 180, 181, 182, 185, 186, 187, 194, 195, 196, 199, 200, 201, 208, 209, 210, 213, 214, 215, 222, 223, 224, 227, 228, 229, 236, 237, 238, 241, 242, 243, 250, 251, 252, 253, 254, 255, 262, 263, 264, 267, 268, 269, 276, 277, 278, 281, 282, 283, 290, 291, 292, 295, 296, 297, 91, 94, 95, 105, 106, 107, 108, 119, 120, 121, 122, 132, 133, 134, 135, 146, 147, 148, 149, 160, 161, 162, 163, 174, 175, 176, 177, 188, 189, 190, 191, 202, 203, 204, 205, 216, 217, 218, 219, 230, 231, 232, 233, 244, 245, 246, 247, 256, 257, 258, 259, 270, 271, 272, 273, 284, 285, 286, 287, 298, 299, 300, 301, 302, 303, 304, 305, 39, 40, 41, 306, 307, 308, 309, 310, 311, 312, 313, 314, 5, 15, 16, 17, 18, 19, 24, 29, 30, 31, 315, 316, 329, 22, 23, 342, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 343, 344]
366 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, pure)) float __ocml_exp2_f32(float);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 256))) r_3_16_16_16_64_4_16(float* data0_768, float* data1_196608, float* data2_16777216) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  __attribute__((shared, aligned(16)))float buf3[256];\n  int lidx1 = __ockl_get_local_id(1); /* 16 */\n  int gidx0 = __ockl_get_group_id(0); /* 16 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int gidx1 = __ockl_get_group_id(1); /* 3 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    *(buf2+0) = 0.0f;\n    for (int Lidx0_256 = 0; Lidx0_256 < 4; Lidx0_256++) {\n      for (int Lidx1 = 0; Lidx1 < 4; Lidx1++) {\n        int alu3 = ((Lidx0*192)+(Lidx0_256*48)+(lidx1*3)+gidx1+(Lidx1*49152));\n        float val0 = (*(data1_196608+alu3));\n        int alu4 = (alu0+(Lidx1<<12)+((Lidx0<<20)+(Lidx0_256<<18)+(lidx1<<14)));\n        float val1 = (*(data2_16777216+alu4));\n        float val2 = (*(data1_196608+(alu3+3072)));\n        float val3 = (*(data2_16777216+(alu4+256)));\n        float val4 = (*(data1_196608+(alu3+6144)));\n        float val5 = (*(data2_16777216+(alu4+512)));\n        float val6 = (*(data1_196608+(alu3+9216)));\n        float val7 = (*(data2_16777216+(alu4+768)));\n        float val8 = (*(data1_196608+(alu3+12288)));\n        float val9 = (*(data2_16777216+(alu4+1024)));\n        float val10 = (*(data1_196608+(alu3+15360)));\n        float val11 = (*(data2_16777216+(alu4+1280)));\n        float val12 = (*(data1_196608+(alu3+18432)));\n        float val13 = (*(data2_16777216+(alu4+1536)));\n        float val14 = (*(data1_196608+(alu3+21504)));\n        float val15 = (*(data2_16777216+(alu4+1792)));\n        float val16 = (*(data1_196608+(alu3+24576)));\n        float val17 = (*(data2_16777216+(alu4+2048)));\n        float val18 = (*(data1_196608+(alu3+27648)));\n        float val19 = (*(data2_16777216+(alu4+2304)));\n        float val20 = (*(data1_196608+(alu3+30720)));\n        float val21 = (*(data2_16777216+(alu4+2560)));\n        float val22 = (*(data1_196608+(alu3+33792)));\n        float val23 = (*(data2_16777216+(alu4+2816)));\n        float val24 = (*(data1_196608+(alu3+36864)));\n        float val25 = (*(data2_16777216+(alu4+3072)));\n        float val26 = (*(data1_196608+(alu3+39936)));\n        float val27 = (*(data2_16777216+(alu4+3328)));\n        float val28 = (*(data1_196608+(alu3+43008)));\n        float val29 = (*(data2_16777216+(alu4+3584)));\n        float val30 = (*(data1_196608+(alu3+46080)));\n        float val31 = (*(data2_16777216+(alu4+3840)));\n        *(buf2+0) = ((*(buf2+0))+(__ocml_exp2_f32(((val0+val1)*1.4426950216293335f))+__ocml_exp2_f32(((val2+val3)*1.4426950216293335f))+__ocml_exp2_f32(((val4+val5)*1.4426950216293335f))+__ocml_exp2_f32(((val6+val7)*1.4426950216293335f))+__ocml_exp2_f32(((val8+val9)*1.4426950216293335f))+__ocml_exp2_f32(((val10+val11)*1.4426950216293335f))+__ocml_exp2_f32(((val12+val13)*1.4426950216293335f))+__ocml_exp2_f32(((val14+val15)*1.4426950216293335f))+__ocml_exp2_f32(((val16+val17)*1.4426950216293335f))+__ocml_exp2_f32(((val18+val19)*1.4426950216293335f))+__ocml_exp2_f32(((val20+val21)*1.4426950216293335f))+__ocml_exp2_f32(((val22+val23)*1.4426950216293335f))+__ocml_exp2_f32(((val24+val25)*1.4426950216293335f))+__ocml_exp2_f32(((val26+val27)*1.4426950216293335f))+__ocml_exp2_f32(((val28+val29)*1.4426950216293335f))+__ocml_exp2_f32(((val30+val31)*1.4426950216293335f))));\n      }\n    }\n    *(buf1+0) = ((*(buf1+0))+(*(buf2+0)));\n  }\n  int alu10 = (lidx0<<4);\n  *(buf3+(alu10+lidx1)) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx1==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx105 = 0; Lidx105 < 16; Lidx105++) {\n      float val32 = (*(buf3+(alu10+Lidx105)));\n      *(buf0+0) = ((*(buf0+0))+val32);\n    }\n    *(data0_768+(alu0+(gidx1<<8))) = (*(buf0+0));\n  }\n}"
367 Ops.PROGRAM dtypes.void [344, 365, 366] ProgramInfo(global_size=(16, 3, 1), local_size=(16, 16, 1), params=(%1, %54, %72), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
368 Ops.SINK dtypes.void [341, 367]

