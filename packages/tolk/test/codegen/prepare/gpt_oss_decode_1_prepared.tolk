# tolk D473 golden=25e1d21fe8ddef39d26cdd5e0d953000
0 Ops.CONST dtypes.weakint [] 1024
1 Ops.EXTERN dtypes.f16 [0] ParamArg(slot=7, dtype=dtypes.f16, device="CPU")
2 Ops.CONST dtypes.weakint [] 1
3 Ops.PARAM dtypes.f32 [2] ParamArg(slot=0, dtype=dtypes.f32)
4 Ops.CONST dtypes.weakint [] 0
5 Ops.INDEX dtypes.f32 [3, 4]
6 Ops.CONST dtypes.weakint [] 64
7 Ops.PARAM dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32)
8 Ops.RANGE dtypes.weakint [6] (AxisType.WEAK, 0)
9 Ops.INDEX dtypes.f32 [7, 8]
10 Ops.MUL dtypes.f32 [9, 9]
11 Ops.REDUCE dtypes.f32 [10, 8] (Ops.ADD, 0)
12 Ops.CONST dtypes.weakfloat [] 0.015625
13 Ops.MUL dtypes.f32 [11, 12]
14 Ops.CONST dtypes.weakfloat [] 1e-05
15 Ops.ADD dtypes.f32 [13, 14]
16 Ops.SQRT dtypes.f32 [15]
17 Ops.RECIP dtypes.f32 [16]
18 Ops.STORE dtypes.void [5, 17]
19 Ops.SINK dtypes.void [18] KernelInfo()
20 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=75, dtype=dtypes.f32, device="CPU")
21 Ops.PARAM dtypes.f32 [6] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
22 Ops.CALL dtypes.void [19, 20, 21] CallInfo()
23 Ops.PARAM dtypes.f32 [6] ParamArg(slot=0, dtype=dtypes.f32)
24 Ops.RANGE dtypes.weakint [6] (AxisType.WEAK, 1)
25 Ops.INDEX dtypes.f32 [23, 24]
26 Ops.PARAM dtypes.f32 [2] ParamArg(slot=2, dtype=dtypes.f32)
27 Ops.INDEX dtypes.f32 [26, 4]
28 Ops.MUL dtypes.f32 [9, 27]
29 Ops.PARAM dtypes.f32 [6] ParamArg(slot=3, dtype=dtypes.f32)
30 Ops.INDEX dtypes.f32 [29, 8]
31 Ops.MUL dtypes.f32 [28, 30]
32 Ops.CONST dtypes.weakint [] 4096
33 Ops.PARAM dtypes.f32 [32] ParamArg(slot=4, dtype=dtypes.f32)
34 Ops.MUL dtypes.weakint [24, 6]
35 Ops.ADD dtypes.weakint [34, 8]
36 Ops.INDEX dtypes.f32 [33, 35]
37 Ops.MUL dtypes.f32 [31, 36]
38 Ops.REDUCE dtypes.f32 [37, 8] (Ops.ADD, 0)
39 Ops.PARAM dtypes.f32 [6] ParamArg(slot=5, dtype=dtypes.f32)
40 Ops.INDEX dtypes.f32 [39, 24]
41 Ops.ADD dtypes.f32 [38, 40]
42 Ops.STORE dtypes.void [25, 41]
43 Ops.END dtypes.void [42, 24]
44 Ops.SINK dtypes.void [43] KernelInfo()
45 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=74, dtype=dtypes.f32, device="CPU")
46 Ops.PARAM dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
47 Ops.PARAM dtypes.f32 [32] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
48 Ops.PARAM dtypes.f32 [6] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
49 Ops.CALL dtypes.void [44, 45, 21, 20, 46, 47, 48] CallInfo()
50 Ops.CONST dtypes.weakint [] 32
51 Ops.PARAM dtypes.f32 [50] ParamArg(slot=0, dtype=dtypes.f32)
52 Ops.RANGE dtypes.weakint [50] (AxisType.WEAK, 1)
53 Ops.INDEX dtypes.f32 [51, 52]
54 Ops.CONST dtypes.weakint [] 2048
55 Ops.PARAM dtypes.f32 [54] ParamArg(slot=4, dtype=dtypes.f32)
56 Ops.MUL dtypes.weakint [52, 6]
57 Ops.ADD dtypes.weakint [56, 8]
58 Ops.INDEX dtypes.f32 [55, 57]
59 Ops.MUL dtypes.f32 [31, 58]
60 Ops.REDUCE dtypes.f32 [59, 8] (Ops.ADD, 0)
61 Ops.PARAM dtypes.f32 [50] ParamArg(slot=5, dtype=dtypes.f32)
62 Ops.INDEX dtypes.f32 [61, 52]
63 Ops.ADD dtypes.f32 [60, 62]
64 Ops.STORE dtypes.void [53, 63]
65 Ops.END dtypes.void [64, 52]
66 Ops.SINK dtypes.void [65] KernelInfo()
67 Ops.ALLOC dtypes.f32 [50] ParamArg(slot=76, dtype=dtypes.f32, device="CPU")
68 Ops.PARAM dtypes.f32 [54] ParamArg(slot=7, dtype=dtypes.f32, device="CPU")
69 Ops.PARAM dtypes.f32 [50] ParamArg(slot=8, dtype=dtypes.f32, device="CPU")
70 Ops.CALL dtypes.void [66, 67, 21, 20, 46, 68, 69] CallInfo()
71 Ops.PARAM dtypes.f16 [0] ParamArg(slot=0, dtype=dtypes.f16)
72 Ops.STACK dtypes.void []
73 Ops.PARAM dtypes.weakint [72] ParamArg(slot=1, dtype=dtypes.weakint, vmin_vmax=(0, 15), addrspace=AddrSpace.ALU)
74 Ops.CONST dtypes.weakint [] 16
75 Ops.MUL dtypes.weakint [73, 74]
76 Ops.RANGE dtypes.weakint [74] (AxisType.WEAK, 3)
77 Ops.ADD dtypes.weakint [75, 76]
78 Ops.CONST dtypes.weakint [] 2
79 Ops.RANGE dtypes.weakint [78] (AxisType.WEAK, 2)
80 Ops.CONST dtypes.weakint [] 256
81 Ops.MUL dtypes.weakint [79, 80]
82 Ops.ADD dtypes.weakint [77, 81]
83 Ops.RANGE dtypes.weakint [78] (AxisType.WEAK, 1)
84 Ops.CONST dtypes.weakint [] 512
85 Ops.MUL dtypes.weakint [83, 84]
86 Ops.ADD dtypes.weakint [82, 85]
87 Ops.INDEX dtypes.f16 [71, 86]
88 Ops.CMPLT dtypes.bool [83, 2]
89 Ops.CONST dtypes.weakint [] 8
90 Ops.CMPLT dtypes.bool [76, 89]
91 Ops.PARAM dtypes.f32 [50] ParamArg(slot=2, dtype=dtypes.f32)
92 Ops.MUL dtypes.weakint [79, 74]
93 Ops.MOD dtypes.weakint [76, 89]
94 Ops.ADD dtypes.weakint [92, 93]
95 Ops.INDEX dtypes.f32 [91, 94]
96 Ops.PARAM dtypes.f32 [80] ParamArg(slot=3, dtype=dtypes.f32)
97 Ops.ADD dtypes.weakint [75, 93]
98 Ops.INDEX dtypes.f32 [96, 97]
99 Ops.MUL dtypes.f32 [95, 98]
100 Ops.ADD dtypes.weakint [94, 89]
101 Ops.INDEX dtypes.f32 [91, 100]
102 Ops.ADD dtypes.weakint [93, 89]
103 Ops.ADD dtypes.weakint [75, 102]
104 Ops.INDEX dtypes.f32 [96, 103]
105 Ops.MUL dtypes.f32 [101, 104]
106 Ops.CONST dtypes.weakfloat [] -1.0
107 Ops.MUL dtypes.f32 [105, 106]
108 Ops.ADD dtypes.f32 [99, 107]
109 Ops.MUL dtypes.f32 [101, 98]
110 Ops.MUL dtypes.f32 [95, 104]
111 Ops.ADD dtypes.f32 [109, 110]
112 Ops.WHERE dtypes.f32 [90, 108, 111]
113 Ops.PARAM dtypes.f32 [6] ParamArg(slot=4, dtype=dtypes.f32)
114 Ops.INDEX dtypes.f32 [113, 8]
115 Ops.PARAM dtypes.f32 [2] ParamArg(slot=5, dtype=dtypes.f32)
116 Ops.INDEX dtypes.f32 [115, 4]
117 Ops.MUL dtypes.f32 [114, 116]
118 Ops.PARAM dtypes.f32 [6] ParamArg(slot=6, dtype=dtypes.f32)
119 Ops.INDEX dtypes.f32 [118, 8]
120 Ops.MUL dtypes.f32 [117, 119]
121 Ops.PARAM dtypes.f32 [54] ParamArg(slot=7, dtype=dtypes.f32)
122 Ops.ADD dtypes.weakint [92, 76]
123 Ops.MUL dtypes.weakint [122, 6]
124 Ops.ADD dtypes.weakint [123, 8]
125 Ops.INDEX dtypes.f32 [121, 124]
126 Ops.MUL dtypes.f32 [120, 125]
127 Ops.REDUCE dtypes.f32 [126, 8] (Ops.ADD, 0)
128 Ops.PARAM dtypes.f32 [50] ParamArg(slot=8, dtype=dtypes.f32)
129 Ops.INDEX dtypes.f32 [128, 122]
130 Ops.ADD dtypes.f32 [127, 129]
131 Ops.WHERE dtypes.f32 [88, 112, 130]
132 Ops.CAST dtypes.f16 [131] dtypes.f16
133 Ops.STORE dtypes.void [87, 132]
134 Ops.END dtypes.void [133, 83, 79, 76]
135 Ops.SINK dtypes.void [134] KernelInfo()
136 Ops.PARAM dtypes.f16 [0] ParamArg(slot=6, dtype=dtypes.f16, device="CPU")
137 Ops.PARAM dtypes.weakint [72] ParamArg(slot=5, dtype=dtypes.weakint, vmin_vmax=(0, 15), addrspace=AddrSpace.ALU)
138 Ops.PARAM dtypes.f32 [80] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
139 Ops.PARAM dtypes.f32 [54] ParamArg(slot=9, dtype=dtypes.f32, device="CPU")
140 Ops.PARAM dtypes.f32 [50] ParamArg(slot=10, dtype=dtypes.f32, device="CPU")
141 Ops.CALL dtypes.void [135, 136, 137, 67, 138, 21, 20, 46, 139, 140] CallInfo()
142 Ops.CONST dtypes.weakint [] 68
143 Ops.PARAM dtypes.f32 [142] ParamArg(slot=0, dtype=dtypes.f32)
144 Ops.CONST dtypes.weakint [] 4
145 Ops.RANGE dtypes.weakint [144] (AxisType.WEAK, 1)
146 Ops.CONST dtypes.weakint [] 17
147 Ops.MUL dtypes.weakint [145, 146]
148 Ops.ADD dtypes.weakint [73, 78]
149 Ops.RANGE dtypes.weakint [148] (AxisType.WEAK, 2)
150 Ops.ADD dtypes.weakint [147, 149]
151 Ops.INDEX dtypes.f32 [143, 150]
152 Ops.RANGE dtypes.weakint [74] (AxisType.WEAK, 0)
153 Ops.CMPLT dtypes.bool [152, 89]
154 Ops.PARAM dtypes.f32 [6] ParamArg(slot=2, dtype=dtypes.f32)
155 Ops.MUL dtypes.weakint [145, 74]
156 Ops.MOD dtypes.weakint [152, 89]
157 Ops.ADD dtypes.weakint [155, 156]
158 Ops.INDEX dtypes.f32 [154, 157]
159 Ops.PARAM dtypes.weakint [72] ParamArg(slot=4, dtype=dtypes.weakint, vmin_vmax=(0, 15), addrspace=AddrSpace.ALU)
160 Ops.MUL dtypes.weakint [159, 74]
161 Ops.ADD dtypes.weakint [160, 156]
162 Ops.INDEX dtypes.f32 [96, 161]
163 Ops.MUL dtypes.f32 [158, 162]
164 Ops.ADD dtypes.weakint [157, 89]
165 Ops.INDEX dtypes.f32 [154, 164]
166 Ops.ADD dtypes.weakint [156, 89]
167 Ops.ADD dtypes.weakint [160, 166]
168 Ops.INDEX dtypes.f32 [96, 167]
169 Ops.MUL dtypes.f32 [165, 168]
170 Ops.MUL dtypes.f32 [169, 106]
171 Ops.ADD dtypes.f32 [163, 170]
172 Ops.MUL dtypes.f32 [165, 162]
173 Ops.MUL dtypes.f32 [158, 168]
174 Ops.ADD dtypes.f32 [172, 173]
175 Ops.WHERE dtypes.f32 [153, 171, 174]
176 Ops.ADD dtypes.weakint [160, 50]
177 Ops.MUL dtypes.weakint [176, 145]
178 Ops.ADD dtypes.weakint [177, 149]
179 Ops.ADD dtypes.weakint [159, 78]
180 Ops.MOD dtypes.weakint [178, 179]
181 Ops.ADD dtypes.weakint [159, 2]
182 Ops.CMPLT dtypes.bool [180, 181]
183 Ops.MUL dtypes.bool [182, 182]
184 Ops.PARAM dtypes.f16 [0] ParamArg(slot=5, dtype=dtypes.f16)
185 Ops.MOD dtypes.weakint [180, 181]
186 Ops.CONST dtypes.bool [] Invalid
187 Ops.WHERE dtypes.weakint [182, 185, 186]
188 Ops.MUL dtypes.weakint [187, 74]
189 Ops.DIV dtypes.weakint [178, 179]
190 Ops.ADD dtypes.weakint [189, 152]
191 Ops.MOD dtypes.weakint [190, 74]
192 Ops.ADD dtypes.weakint [188, 191]
193 Ops.DIV dtypes.weakint [180, 181]
194 Ops.DIV dtypes.weakint [180, 179]
195 Ops.DIV dtypes.weakint [190, 74]
196 Ops.MOD dtypes.weakint [195, 144]
197 Ops.ADD dtypes.weakint [194, 196]
198 Ops.DIV dtypes.weakint [197, 78]
199 Ops.MOD dtypes.weakint [198, 78]
200 Ops.ADD dtypes.weakint [193, 199]
201 Ops.MOD dtypes.weakint [200, 78]
202 Ops.WHERE dtypes.weakint [182, 201, 186]
203 Ops.MUL dtypes.weakint [202, 80]
204 Ops.ADD dtypes.weakint [192, 203]
205 Ops.MUL dtypes.weakint [4, 84]
206 Ops.ADD dtypes.weakint [204, 205]
207 Ops.INDEX dtypes.f16 [184, 206]
208 Ops.CONST dtypes.weakfloat [] 0.0
209 Ops.WHERE dtypes.f16 [183, 207, 208]
210 Ops.WHERE dtypes.f16 [182, 209, 208]
211 Ops.CONST dtypes.bool [] False
212 Ops.CMPEQ dtypes.bool [182, 211]
213 Ops.CMPLT dtypes.bool [180, 179]
214 Ops.AND dtypes.bool [212, 213]
215 Ops.CAST dtypes.f16 [208] dtypes.f16
216 Ops.WHERE dtypes.f16 [214, 215, 208]
217 Ops.ADD dtypes.f16 [210, 216]
218 Ops.CAST dtypes.f32 [217] dtypes.f32
219 Ops.MUL dtypes.f32 [175, 218]
220 Ops.REDUCE dtypes.f32 [219, 152] (Ops.ADD, 0)
221 Ops.CONST dtypes.weakfloat [] 0.25
222 Ops.MUL dtypes.f32 [220, 221]
223 Ops.CMPLT dtypes.bool [149, 181]
224 Ops.CAST dtypes.i32 [159] dtypes.i32
225 Ops.MOD dtypes.weakint [149, 181]
226 Ops.CAST dtypes.i32 [225] dtypes.i32
227 Ops.CMPLT dtypes.bool [224, 226]
228 Ops.CMPEQ dtypes.bool [227, 211]
229 Ops.CONST dtypes.weakint [] -8
230 Ops.ADD dtypes.i32 [224, 229]
231 Ops.CMPLT dtypes.bool [230, 226]
232 Ops.AND dtypes.bool [228, 231]
233 Ops.CONST dtypes.weakfloat [] -inf
234 Ops.WHERE dtypes.weakfloat [232, 208, 233]
235 Ops.CAST dtypes.f32 [234] dtypes.f32
236 Ops.WHERE dtypes.f32 [223, 235, 208]
237 Ops.CMPEQ dtypes.bool [223, 211]
238 Ops.CMPLT dtypes.bool [149, 179]
239 Ops.AND dtypes.bool [237, 238]
240 Ops.PARAM dtypes.f32 [144] ParamArg(slot=6, dtype=dtypes.f32)
241 Ops.CONST dtypes.weakint [] -1
242 Ops.MUL dtypes.weakint [159, 241]
243 Ops.ADD dtypes.weakint [242, 149]
244 Ops.ADD dtypes.weakint [243, 145]
245 Ops.CONST dtypes.weakint [] 3
246 Ops.ADD dtypes.weakint [244, 245]
247 Ops.MOD dtypes.weakint [246, 144]
248 Ops.WHERE dtypes.weakint [239, 247, 186]
249 Ops.INDEX dtypes.f32 [240, 248]
250 Ops.WHERE dtypes.f32 [239, 249, 208]
251 Ops.ADD dtypes.f32 [236, 250]
252 Ops.ADD dtypes.f32 [222, 251]
253 Ops.STORE dtypes.void [151, 252]
254 Ops.END dtypes.void [253, 145, 149]
255 Ops.SINK dtypes.void [254] KernelInfo()
256 Ops.ALLOC dtypes.f32 [142] ParamArg(slot=73, dtype=dtypes.f32, device="CPU")
257 Ops.PARAM dtypes.f32 [144] ParamArg(slot=11, dtype=dtypes.f32, device="CPU")
258 Ops.CALL dtypes.void [255, 256, 137, 45, 138, 137, 136, 257] CallInfo()
259 Ops.PARAM dtypes.f32 [144] ParamArg(slot=0, dtype=dtypes.f32)
260 Ops.INDEX dtypes.f32 [259, 145]
261 Ops.PARAM dtypes.f32 [142] ParamArg(slot=1, dtype=dtypes.f32)
262 Ops.PARAM dtypes.weakint [72] ParamArg(slot=2, dtype=dtypes.weakint, vmin_vmax=(0, 15), addrspace=AddrSpace.ALU)
263 Ops.ADD dtypes.weakint [262, 78]
264 Ops.RANGE dtypes.weakint [263] (AxisType.WEAK, 0)
265 Ops.ADD dtypes.weakint [147, 264]
266 Ops.INDEX dtypes.f32 [261, 265]
267 Ops.REDUCE dtypes.f32 [266, 264] (Ops.MAX, 0)
268 Ops.MUL dtypes.f32 [267, 106]
269 Ops.STORE dtypes.void [260, 268]
270 Ops.END dtypes.void [269, 145]
271 Ops.SINK dtypes.void [270] KernelInfo()
272 Ops.ALLOC dtypes.f32 [144] ParamArg(slot=77, dtype=dtypes.f32, device="CPU")
273 Ops.CALL dtypes.void [271, 272, 256, 137] CallInfo()
274 Ops.PARAM dtypes.f32 [144] ParamArg(slot=3, dtype=dtypes.f32)
275 Ops.INDEX dtypes.f32 [274, 145]
276 Ops.ADD dtypes.f32 [266, 275]
277 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
278 Ops.MUL dtypes.f32 [276, 277]
279 Ops.EXP2 dtypes.f32 [278]
280 Ops.REDUCE dtypes.f32 [279, 264] (Ops.ADD, 0)
281 Ops.RECIP dtypes.f32 [280]
282 Ops.STORE dtypes.void [260, 281]
283 Ops.END dtypes.void [282, 145]
284 Ops.SINK dtypes.void [283] KernelInfo()
285 Ops.ALLOC dtypes.f32 [144] ParamArg(slot=78, dtype=dtypes.f32, device="CPU")
286 Ops.CALL dtypes.void [284, 285, 256, 137, 272] CallInfo()
287 Ops.RANGE dtypes.weakint [144] (AxisType.WEAK, 0)
288 Ops.MUL dtypes.weakint [287, 146]
289 Ops.RANGE dtypes.weakint [148] (AxisType.WEAK, 1)
290 Ops.ADD dtypes.weakint [288, 289]
291 Ops.INDEX dtypes.f32 [143, 290]
292 Ops.PARAM dtypes.f32 [142] ParamArg(slot=2, dtype=dtypes.f32)
293 Ops.INDEX dtypes.f32 [292, 290]
294 Ops.INDEX dtypes.f32 [274, 287]
295 Ops.ADD dtypes.f32 [293, 294]
296 Ops.MUL dtypes.f32 [295, 277]
297 Ops.EXP2 dtypes.f32 [296]
298 Ops.PARAM dtypes.f32 [144] ParamArg(slot=4, dtype=dtypes.f32)
299 Ops.INDEX dtypes.f32 [298, 287]
300 Ops.MUL dtypes.f32 [297, 299]
301 Ops.STORE dtypes.void [291, 300]
302 Ops.END dtypes.void [301, 287, 289]
303 Ops.SINK dtypes.void [302] KernelInfo()
304 Ops.ALLOC dtypes.f32 [142] ParamArg(slot=72, dtype=dtypes.f32, device="CPU")
305 Ops.CALL dtypes.void [303, 304, 137, 256, 272, 285] CallInfo()
306 Ops.RANGE dtypes.weakint [74] (AxisType.WEAK, 2)
307 Ops.ADD dtypes.weakint [155, 306]
308 Ops.INDEX dtypes.f32 [23, 307]
309 Ops.PARAM dtypes.weakint [72] ParamArg(slot=3, dtype=dtypes.weakint, vmin_vmax=(0, 15), addrspace=AddrSpace.ALU)
310 Ops.ADD dtypes.weakint [309, 2]
311 Ops.CMPLT dtypes.bool [264, 310]
312 Ops.MUL dtypes.bool [311, 311]
313 Ops.PARAM dtypes.f16 [0] ParamArg(slot=4, dtype=dtypes.f16)
314 Ops.MOD dtypes.weakint [264, 310]
315 Ops.WHERE dtypes.weakint [311, 314, 186]
316 Ops.MUL dtypes.weakint [315, 74]
317 Ops.ADD dtypes.weakint [316, 306]
318 Ops.DIV dtypes.weakint [264, 310]
319 Ops.DIV dtypes.weakint [145, 78]
320 Ops.ADD dtypes.weakint [318, 319]
321 Ops.MOD dtypes.weakint [320, 78]
322 Ops.WHERE dtypes.weakint [311, 321, 186]
323 Ops.MUL dtypes.weakint [322, 80]
324 Ops.ADD dtypes.weakint [317, 323]
325 Ops.MUL dtypes.weakint [2, 84]
326 Ops.ADD dtypes.weakint [324, 325]
327 Ops.INDEX dtypes.f16 [313, 326]
328 Ops.WHERE dtypes.f16 [312, 327, 208]
329 Ops.WHERE dtypes.f16 [311, 328, 208]
330 Ops.CMPEQ dtypes.bool [311, 211]
331 Ops.ADD dtypes.weakint [309, 78]
332 Ops.CMPLT dtypes.bool [264, 331]
333 Ops.AND dtypes.bool [330, 332]
334 Ops.WHERE dtypes.f16 [333, 215, 208]
335 Ops.ADD dtypes.f16 [329, 334]
336 Ops.CAST dtypes.f32 [335] dtypes.f32
337 Ops.MUL dtypes.f32 [266, 336]
338 Ops.REDUCE dtypes.f32 [337, 264] (Ops.ADD, 0)
339 Ops.STORE dtypes.void [308, 338]
340 Ops.END dtypes.void [339, 145, 306]
341 Ops.SINK dtypes.void [340] KernelInfo()
342 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=71, dtype=dtypes.f32, device="CPU")
343 Ops.CALL dtypes.void [341, 342, 304, 137, 137, 136] CallInfo()
344 Ops.INDEX dtypes.f32 [7, 24]
345 Ops.INDEX dtypes.f32 [154, 8]
346 Ops.PARAM dtypes.f32 [32] ParamArg(slot=3, dtype=dtypes.f32)
347 Ops.INDEX dtypes.f32 [346, 35]
348 Ops.MUL dtypes.f32 [345, 347]
349 Ops.REDUCE dtypes.f32 [348, 8] (Ops.ADD, 0)
350 Ops.INDEX dtypes.f32 [113, 24]
351 Ops.ADD dtypes.f32 [349, 350]
352 Ops.ADD dtypes.f32 [344, 351]
353 Ops.STORE dtypes.void [25, 352]
354 Ops.END dtypes.void [353, 24]
355 Ops.SINK dtypes.void [354] KernelInfo()
356 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=70, dtype=dtypes.f32, device="CPU")
357 Ops.PARAM dtypes.f32 [32] ParamArg(slot=12, dtype=dtypes.f32, device="CPU")
358 Ops.PARAM dtypes.f32 [6] ParamArg(slot=13, dtype=dtypes.f32, device="CPU")
359 Ops.CALL dtypes.void [355, 356, 21, 342, 357, 358] CallInfo()
360 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=83, dtype=dtypes.f32, device="CPU")
361 Ops.CALL dtypes.void [19, 360, 356] CallInfo()
362 Ops.PARAM dtypes.f32 [80] ParamArg(slot=4, dtype=dtypes.f32)
363 Ops.MUL dtypes.weakint [145, 6]
364 Ops.ADD dtypes.weakint [363, 8]
365 Ops.INDEX dtypes.f32 [362, 364]
366 Ops.MUL dtypes.f32 [31, 365]
367 Ops.REDUCE dtypes.f32 [366, 8] (Ops.ADD, 0)
368 Ops.PARAM dtypes.f32 [144] ParamArg(slot=5, dtype=dtypes.f32)
369 Ops.INDEX dtypes.f32 [368, 145]
370 Ops.ADD dtypes.f32 [367, 369]
371 Ops.STORE dtypes.void [260, 370]
372 Ops.END dtypes.void [371, 145]
373 Ops.SINK dtypes.void [372] KernelInfo()
374 Ops.ALLOC dtypes.f32 [144] ParamArg(slot=85, dtype=dtypes.f32, device="CPU")
375 Ops.PARAM dtypes.f32 [6] ParamArg(slot=14, dtype=dtypes.f32, device="CPU")
376 Ops.PARAM dtypes.f32 [80] ParamArg(slot=15, dtype=dtypes.f32, device="CPU")
377 Ops.PARAM dtypes.f32 [144] ParamArg(slot=16, dtype=dtypes.f32, device="CPU")
378 Ops.CALL dtypes.void [373, 374, 356, 360, 375, 376, 377] CallInfo()
379 Ops.PARAM dtypes.i32 [144] ParamArg(slot=0, dtype=dtypes.i32)
380 Ops.INDEX dtypes.i32 [379, 145]
381 Ops.PARAM dtypes.f32 [144] ParamArg(slot=1, dtype=dtypes.f32)
382 Ops.INDEX dtypes.f32 [381, 287]
383 Ops.INDEX dtypes.f32 [381, 145]
384 Ops.CMPLT dtypes.bool [382, 383]
385 Ops.CMPEQ dtypes.bool [383, 382]
386 Ops.CAST dtypes.i32 [145] dtypes.i32
387 Ops.CAST dtypes.i32 [287] dtypes.i32
388 Ops.CMPLT dtypes.bool [386, 387]
389 Ops.AND dtypes.bool [385, 388]
390 Ops.OR dtypes.bool [384, 389]
391 Ops.CAST dtypes.i32 [390] dtypes.i32
392 Ops.REDUCE dtypes.i32 [391, 287] (Ops.ADD, 0)
393 Ops.STORE dtypes.void [380, 392]
394 Ops.END dtypes.void [393, 145]
395 Ops.SINK dtypes.void [394] KernelInfo()
396 Ops.ALLOC dtypes.i32 [144] ParamArg(slot=84, dtype=dtypes.i32, device="CPU")
397 Ops.CALL dtypes.void [395, 396, 374] CallInfo()
398 Ops.MUL dtypes.weakint [79, 50]
399 Ops.RANGE dtypes.weakint [50] (AxisType.WEAK, 3)
400 Ops.ADD dtypes.weakint [398, 399]
401 Ops.INDEX dtypes.f32 [23, 400]
402 Ops.MUL dtypes.f32 [344, 27]
403 Ops.INDEX dtypes.f32 [29, 24]
404 Ops.MUL dtypes.f32 [402, 403]
405 Ops.PARAM dtypes.i32 [144] ParamArg(slot=4, dtype=dtypes.i32)
406 Ops.INDEX dtypes.i32 [405, 4]
407 Ops.ADD dtypes.weakint [79, 78]
408 Ops.CAST dtypes.i32 [407] dtypes.i32
409 Ops.CMPEQ dtypes.bool [406, 408]
410 Ops.INDEX dtypes.i32 [405, 2]
411 Ops.CMPEQ dtypes.bool [410, 408]
412 Ops.OR dtypes.bool [409, 411]
413 Ops.INDEX dtypes.i32 [405, 78]
414 Ops.CMPEQ dtypes.bool [413, 408]
415 Ops.OR dtypes.bool [412, 414]
416 Ops.INDEX dtypes.i32 [405, 245]
417 Ops.CMPEQ dtypes.bool [416, 408]
418 Ops.OR dtypes.bool [415, 417]
419 Ops.CONST dtypes.weakfloat [] 3.0
420 Ops.CONST dtypes.weakfloat [] 2.0
421 Ops.CONST dtypes.weakfloat [] 1.0
422 Ops.CAST dtypes.f32 [421] dtypes.f32
423 Ops.CAST dtypes.f32 [208] dtypes.f32
424 Ops.WHERE dtypes.f32 [411, 422, 423]
425 Ops.WHERE dtypes.f32 [414, 420, 424]
426 Ops.WHERE dtypes.f32 [417, 419, 425]
427 Ops.WHERE dtypes.f32 [418, 426, 208]
428 Ops.CAST dtypes.i32 [427] dtypes.i32
429 Ops.CMPEQ dtypes.bool [428, 387]
430 Ops.CONST dtypes.weakint [] 8192
431 Ops.PARAM dtypes.f32 [430] ParamArg(slot=5, dtype=dtypes.f32)
432 Ops.MUL dtypes.weakint [399, 6]
433 Ops.ADD dtypes.weakint [432, 24]
434 Ops.MUL dtypes.weakint [287, 54]
435 Ops.ADD dtypes.weakint [433, 434]
436 Ops.INDEX dtypes.f32 [431, 435]
437 Ops.WHERE dtypes.f32 [429, 436, 208]
438 Ops.REDUCE dtypes.f32 [437, 287] (Ops.ADD, 0)
439 Ops.MUL dtypes.f32 [404, 438]
440 Ops.REDUCE dtypes.f32 [439, 24] (Ops.ADD, 0)
441 Ops.STORE dtypes.void [401, 440]
442 Ops.END dtypes.void [441, 79, 399]
443 Ops.SINK dtypes.void [442] KernelInfo()
444 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=82, dtype=dtypes.f32, device="CPU")
445 Ops.PARAM dtypes.f32 [430] ParamArg(slot=17, dtype=dtypes.f32, device="CPU")
446 Ops.CALL dtypes.void [443, 444, 356, 360, 375, 396, 445] CallInfo()
447 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=87, dtype=dtypes.f32, device="CPU")
448 Ops.PARAM dtypes.f32 [430] ParamArg(slot=19, dtype=dtypes.f32, device="CPU")
449 Ops.CALL dtypes.void [443, 447, 356, 360, 375, 396, 448] CallInfo()
450 Ops.PARAM dtypes.f32 [78] ParamArg(slot=0, dtype=dtypes.f32)
451 Ops.INDEX dtypes.f32 [450, 83]
452 Ops.PARAM dtypes.i32 [144] ParamArg(slot=1, dtype=dtypes.i32)
453 Ops.INDEX dtypes.i32 [452, 4]
454 Ops.ADD dtypes.weakint [83, 78]
455 Ops.CAST dtypes.i32 [454] dtypes.i32
456 Ops.CMPEQ dtypes.bool [453, 455]
457 Ops.INDEX dtypes.i32 [452, 2]
458 Ops.CMPEQ dtypes.bool [457, 455]
459 Ops.OR dtypes.bool [456, 458]
460 Ops.INDEX dtypes.i32 [452, 78]
461 Ops.CMPEQ dtypes.bool [460, 455]
462 Ops.OR dtypes.bool [459, 461]
463 Ops.INDEX dtypes.i32 [452, 245]
464 Ops.CMPEQ dtypes.bool [463, 455]
465 Ops.OR dtypes.bool [462, 464]
466 Ops.WHERE dtypes.f32 [458, 422, 423]
467 Ops.WHERE dtypes.f32 [461, 420, 466]
468 Ops.WHERE dtypes.f32 [464, 419, 467]
469 Ops.WHERE dtypes.f32 [465, 468, 208]
470 Ops.CAST dtypes.i32 [469] dtypes.i32
471 Ops.CMPEQ dtypes.bool [470, 387]
472 Ops.PARAM dtypes.f32 [144] ParamArg(slot=2, dtype=dtypes.f32)
473 Ops.INDEX dtypes.f32 [472, 287]
474 Ops.WHERE dtypes.f32 [471, 473, 208]
475 Ops.REDUCE dtypes.f32 [474, 287] (Ops.ADD, 0)
476 Ops.STORE dtypes.void [451, 475]
477 Ops.END dtypes.void [476, 83]
478 Ops.SINK dtypes.void [477] KernelInfo()
479 Ops.ALLOC dtypes.f32 [78] ParamArg(slot=88, dtype=dtypes.f32, device="CPU")
480 Ops.CALL dtypes.void [478, 479, 396, 374] CallInfo()
481 Ops.MUL dtypes.weakint [83, 50]
482 Ops.RANGE dtypes.weakint [50] (AxisType.WEAK, 2)
483 Ops.ADD dtypes.weakint [481, 482]
484 Ops.INDEX dtypes.f32 [23, 483]
485 Ops.CONST dtypes.weakfloat [] 7.0
486 Ops.INDEX dtypes.f32 [7, 483]
487 Ops.PARAM dtypes.i32 [144] ParamArg(slot=2, dtype=dtypes.i32)
488 Ops.INDEX dtypes.i32 [487, 4]
489 Ops.CMPEQ dtypes.bool [488, 455]
490 Ops.INDEX dtypes.i32 [487, 2]
491 Ops.CMPEQ dtypes.bool [490, 455]
492 Ops.OR dtypes.bool [489, 491]
493 Ops.INDEX dtypes.i32 [487, 78]
494 Ops.CMPEQ dtypes.bool [493, 455]
495 Ops.OR dtypes.bool [492, 494]
496 Ops.INDEX dtypes.i32 [487, 245]
497 Ops.CMPEQ dtypes.bool [496, 455]
498 Ops.OR dtypes.bool [495, 497]
499 Ops.WHERE dtypes.f32 [491, 422, 423]
500 Ops.WHERE dtypes.f32 [494, 420, 499]
501 Ops.WHERE dtypes.f32 [497, 419, 500]
502 Ops.WHERE dtypes.f32 [498, 501, 208]
503 Ops.CAST dtypes.i32 [502] dtypes.i32
504 Ops.CMPEQ dtypes.bool [503, 387]
505 Ops.CONST dtypes.weakint [] 128
506 Ops.PARAM dtypes.f32 [505] ParamArg(slot=3, dtype=dtypes.f32)
507 Ops.MUL dtypes.weakint [287, 50]
508 Ops.ADD dtypes.weakint [507, 482]
509 Ops.INDEX dtypes.f32 [506, 508]
510 Ops.WHERE dtypes.f32 [504, 509, 208]
511 Ops.REDUCE dtypes.f32 [510, 287] (Ops.ADD, 0)
512 Ops.ADD dtypes.f32 [486, 511]
513 Ops.CMPLT dtypes.bool [485, 512]
514 Ops.WHERE dtypes.f32 [513, 485, 512]
515 Ops.STORE dtypes.void [484, 514]
516 Ops.END dtypes.void [515, 83, 482]
517 Ops.SINK dtypes.void [516] KernelInfo()
518 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=81, dtype=dtypes.f32, device="CPU")
519 Ops.PARAM dtypes.f32 [505] ParamArg(slot=18, dtype=dtypes.f32, device="CPU")
520 Ops.CALL dtypes.void [517, 518, 444, 396, 519] CallInfo()
521 Ops.PARAM dtypes.f32 [78] ParamArg(slot=1, dtype=dtypes.f32)
522 Ops.RANGE dtypes.weakint [78] (AxisType.WEAK, 0)
523 Ops.INDEX dtypes.f32 [521, 522]
524 Ops.REDUCE dtypes.f32 [523, 522] (Ops.MAX, 0)
525 Ops.MUL dtypes.f32 [524, 106]
526 Ops.STORE dtypes.void [5, 525]
527 Ops.SINK dtypes.void [526] KernelInfo()
528 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=89, dtype=dtypes.f32, device="CPU")
529 Ops.CALL dtypes.void [527, 528, 479] CallInfo()
530 Ops.MUL dtypes.weakint [522, 50]
531 Ops.ADD dtypes.weakint [530, 52]
532 Ops.INDEX dtypes.f32 [23, 531]
533 Ops.INDEX dtypes.f32 [7, 531]
534 Ops.CONST dtypes.weakfloat [] -2.4554669595930156
535 Ops.MUL dtypes.f32 [533, 534]
536 Ops.EXP2 dtypes.f32 [535]
537 Ops.ADD dtypes.f32 [421, 536]
538 Ops.RECIP dtypes.f32 [537]
539 Ops.STORE dtypes.void [532, 538]
540 Ops.END dtypes.void [539, 522, 52]
541 Ops.SINK dtypes.void [540] KernelInfo()
542 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=86, dtype=dtypes.f32, device="CPU")
543 Ops.CALL dtypes.void [541, 542, 518] CallInfo()
544 Ops.ADD dtypes.f32 [523, 27]
545 Ops.MUL dtypes.f32 [544, 277]
546 Ops.EXP2 dtypes.f32 [545]
547 Ops.REDUCE dtypes.f32 [546, 522] (Ops.ADD, 0)
548 Ops.RECIP dtypes.f32 [547]
549 Ops.STORE dtypes.void [5, 548]
550 Ops.SINK dtypes.void [549] KernelInfo()
551 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=90, dtype=dtypes.f32, device="CPU")
552 Ops.CALL dtypes.void [550, 551, 479, 528] CallInfo()
553 Ops.INDEX dtypes.f32 [154, 483]
554 Ops.MUL dtypes.f32 [486, 553]
555 Ops.INDEX dtypes.f32 [29, 483]
556 Ops.CMPEQ dtypes.bool [406, 455]
557 Ops.CMPEQ dtypes.bool [410, 455]
558 Ops.OR dtypes.bool [556, 557]
559 Ops.CMPEQ dtypes.bool [413, 455]
560 Ops.OR dtypes.bool [558, 559]
561 Ops.CMPEQ dtypes.bool [416, 455]
562 Ops.OR dtypes.bool [560, 561]
563 Ops.WHERE dtypes.f32 [557, 422, 423]
564 Ops.WHERE dtypes.f32 [559, 420, 563]
565 Ops.WHERE dtypes.f32 [561, 419, 564]
566 Ops.WHERE dtypes.f32 [562, 565, 208]
567 Ops.CAST dtypes.i32 [566] dtypes.i32
568 Ops.CMPEQ dtypes.bool [567, 387]
569 Ops.PARAM dtypes.f32 [505] ParamArg(slot=5, dtype=dtypes.f32)
570 Ops.INDEX dtypes.f32 [569, 508]
571 Ops.WHERE dtypes.f32 [568, 570, 208]
572 Ops.REDUCE dtypes.f32 [571, 287] (Ops.ADD, 0)
573 Ops.ADD dtypes.f32 [555, 572]
574 Ops.CONST dtypes.weakfloat [] -7.0
575 Ops.MAX dtypes.f32 [573, 574]
576 Ops.CMPLT dtypes.bool [485, 575]
577 Ops.WHERE dtypes.f32 [576, 485, 575]
578 Ops.ADD dtypes.f32 [577, 421]
579 Ops.MUL dtypes.f32 [554, 578]
580 Ops.STORE dtypes.void [484, 579]
581 Ops.END dtypes.void [580, 83, 482]
582 Ops.SINK dtypes.void [581] KernelInfo()
583 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=80, dtype=dtypes.f32, device="CPU")
584 Ops.PARAM dtypes.f32 [505] ParamArg(slot=20, dtype=dtypes.f32, device="CPU")
585 Ops.CALL dtypes.void [582, 583, 518, 542, 447, 396, 584] CallInfo()
586 Ops.PARAM dtypes.f32 [505] ParamArg(slot=0, dtype=dtypes.f32)
587 Ops.MUL dtypes.weakint [79, 6]
588 Ops.RANGE dtypes.weakint [6] (AxisType.WEAK, 3)
589 Ops.ADD dtypes.weakint [587, 588]
590 Ops.INDEX dtypes.f32 [586, 589]
591 Ops.ADD dtypes.weakint [398, 52]
592 Ops.INDEX dtypes.f32 [7, 591]
593 Ops.CMPEQ dtypes.bool [488, 408]
594 Ops.CMPEQ dtypes.bool [490, 408]
595 Ops.OR dtypes.bool [593, 594]
596 Ops.CMPEQ dtypes.bool [493, 408]
597 Ops.OR dtypes.bool [595, 596]
598 Ops.CMPEQ dtypes.bool [496, 408]
599 Ops.OR dtypes.bool [597, 598]
600 Ops.WHERE dtypes.f32 [594, 422, 423]
601 Ops.WHERE dtypes.f32 [596, 420, 600]
602 Ops.WHERE dtypes.f32 [598, 419, 601]
603 Ops.WHERE dtypes.f32 [599, 602, 208]
604 Ops.CAST dtypes.i32 [603] dtypes.i32
605 Ops.CMPEQ dtypes.bool [604, 387]
606 Ops.PARAM dtypes.f32 [430] ParamArg(slot=3, dtype=dtypes.f32)
607 Ops.MUL dtypes.weakint [588, 50]
608 Ops.ADD dtypes.weakint [607, 52]
609 Ops.ADD dtypes.weakint [608, 434]
610 Ops.INDEX dtypes.f32 [606, 609]
611 Ops.WHERE dtypes.f32 [605, 610, 208]
612 Ops.REDUCE dtypes.f32 [611, 287] (Ops.ADD, 0)
613 Ops.MUL dtypes.f32 [592, 612]
614 Ops.REDUCE dtypes.f32 [613, 52] (Ops.ADD, 0)
615 Ops.STORE dtypes.void [590, 614]
616 Ops.END dtypes.void [615, 79, 588]
617 Ops.SINK dtypes.void [616] KernelInfo()
618 Ops.ALLOC dtypes.f32 [505] ParamArg(slot=79, dtype=dtypes.f32, device="CPU")
619 Ops.PARAM dtypes.f32 [430] ParamArg(slot=21, dtype=dtypes.f32, device="CPU")
620 Ops.CALL dtypes.void [617, 618, 583, 396, 619] CallInfo()
621 Ops.RANGE dtypes.weakint [6] (AxisType.WEAK, 2)
622 Ops.INDEX dtypes.f32 [23, 621]
623 Ops.INDEX dtypes.f32 [7, 621]
624 Ops.PARAM dtypes.f32 [505] ParamArg(slot=2, dtype=dtypes.f32)
625 Ops.MUL dtypes.weakint [83, 6]
626 Ops.ADD dtypes.weakint [625, 621]
627 Ops.INDEX dtypes.f32 [624, 626]
628 Ops.PARAM dtypes.i32 [144] ParamArg(slot=3, dtype=dtypes.i32)
629 Ops.INDEX dtypes.i32 [628, 4]
630 Ops.CMPEQ dtypes.bool [629, 455]
631 Ops.INDEX dtypes.i32 [628, 2]
632 Ops.CMPEQ dtypes.bool [631, 455]
633 Ops.OR dtypes.bool [630, 632]
634 Ops.INDEX dtypes.i32 [628, 78]
635 Ops.CMPEQ dtypes.bool [634, 455]
636 Ops.OR dtypes.bool [633, 635]
637 Ops.INDEX dtypes.i32 [628, 245]
638 Ops.CMPEQ dtypes.bool [637, 455]
639 Ops.OR dtypes.bool [636, 638]
640 Ops.WHERE dtypes.f32 [632, 422, 423]
641 Ops.WHERE dtypes.f32 [635, 420, 640]
642 Ops.WHERE dtypes.f32 [638, 419, 641]
643 Ops.WHERE dtypes.f32 [639, 642, 208]
644 Ops.CAST dtypes.i32 [643] dtypes.i32
645 Ops.CMPEQ dtypes.bool [644, 387]
646 Ops.MUL dtypes.weakint [287, 6]
647 Ops.ADD dtypes.weakint [646, 621]
648 Ops.INDEX dtypes.f32 [362, 647]
649 Ops.WHERE dtypes.f32 [645, 648, 208]
650 Ops.REDUCE dtypes.f32 [649, 287] (Ops.ADD, 0)
651 Ops.ADD dtypes.f32 [627, 650]
652 Ops.PARAM dtypes.f32 [78] ParamArg(slot=5, dtype=dtypes.f32)
653 Ops.INDEX dtypes.f32 [652, 83]
654 Ops.PARAM dtypes.f32 [2] ParamArg(slot=6, dtype=dtypes.f32)
655 Ops.INDEX dtypes.f32 [654, 4]
656 Ops.ADD dtypes.f32 [653, 655]
657 Ops.MUL dtypes.f32 [656, 277]
658 Ops.EXP2 dtypes.f32 [657]
659 Ops.PARAM dtypes.f32 [2] ParamArg(slot=7, dtype=dtypes.f32)
660 Ops.INDEX dtypes.f32 [659, 4]
661 Ops.MUL dtypes.f32 [658, 660]
662 Ops.MUL dtypes.f32 [651, 661]
663 Ops.REDUCE dtypes.f32 [662, 83] (Ops.ADD, 0)
664 Ops.ADD dtypes.f32 [623, 663]
665 Ops.STORE dtypes.void [622, 664]
666 Ops.END dtypes.void [665, 621]
667 Ops.SINK dtypes.void [666] KernelInfo()
668 Ops.PARAM dtypes.f32 [6] ParamArg(slot=23, dtype=dtypes.f32, device="CPU")
669 Ops.PARAM dtypes.f32 [80] ParamArg(slot=22, dtype=dtypes.f32, device="CPU")
670 Ops.CALL dtypes.void [667, 668, 356, 618, 396, 669, 479, 528, 551] CallInfo()
671 Ops.LINEAR dtypes.void [22, 49, 70, 141, 258, 273, 286, 305, 343, 359, 361, 378, 397, 446, 449, 480, 520, 529, 543, 552, 585, 620, 670]
672 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
673 Ops.STACK dtypes.weakint [2, 2, 6]
674 Ops.RESHAPE dtypes.f32 [672, 673]
675 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
676 Ops.EXTERN dtypes.f32 [32] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
677 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
678 Ops.EXTERN dtypes.f32 [80] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
679 Ops.EXTERN dtypes.weakint [72] ParamArg(slot=6, dtype=dtypes.weakint, vmin_vmax=(0, 15), addrspace=AddrSpace.ALU)
680 Ops.EXTERN dtypes.f32 [54] ParamArg(slot=8, dtype=dtypes.f32, device="CPU")
681 Ops.EXTERN dtypes.f32 [50] ParamArg(slot=9, dtype=dtypes.f32, device="CPU")
682 Ops.EXTERN dtypes.f32 [54] ParamArg(slot=10, dtype=dtypes.f32, device="CPU")
683 Ops.EXTERN dtypes.f32 [50] ParamArg(slot=11, dtype=dtypes.f32, device="CPU")
684 Ops.EXTERN dtypes.f32 [144] ParamArg(slot=12, dtype=dtypes.f32, device="CPU")
685 Ops.EXTERN dtypes.f32 [32] ParamArg(slot=13, dtype=dtypes.f32, device="CPU")
686 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=14, dtype=dtypes.f32, device="CPU")
687 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=15, dtype=dtypes.f32, device="CPU")
688 Ops.EXTERN dtypes.f32 [80] ParamArg(slot=16, dtype=dtypes.f32, device="CPU")
689 Ops.EXTERN dtypes.f32 [144] ParamArg(slot=17, dtype=dtypes.f32, device="CPU")
690 Ops.EXTERN dtypes.f32 [430] ParamArg(slot=18, dtype=dtypes.f32, device="CPU")
691 Ops.EXTERN dtypes.f32 [505] ParamArg(slot=19, dtype=dtypes.f32, device="CPU")
692 Ops.EXTERN dtypes.f32 [430] ParamArg(slot=20, dtype=dtypes.f32, device="CPU")
693 Ops.EXTERN dtypes.f32 [505] ParamArg(slot=21, dtype=dtypes.f32, device="CPU")
694 Ops.EXTERN dtypes.f32 [430] ParamArg(slot=22, dtype=dtypes.f32, device="CPU")
695 Ops.EXTERN dtypes.f32 [80] ParamArg(slot=23, dtype=dtypes.f32, device="CPU")
696 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
697 Ops.RESHAPE dtypes.f32 [696, 673]
698 Ops.CALL dtypes.void [671, 674, 675, 676, 677, 678, 679, 1, 680, 681, 682, 683, 684, 685, 686, 687, 688, 689, 690, 691, 692, 693, 694, 695, 697] CallInfo(precompile=True)
699 Ops.AFTER dtypes.f16 [1, 698]
700 Ops.AFTER dtypes.f32 [696, 698]
701 Ops.SINK dtypes.void [699, 700]

