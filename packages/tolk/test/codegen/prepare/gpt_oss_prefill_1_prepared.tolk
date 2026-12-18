# tolk D473 golden=da321bc6453098243aadc6e4fc80dd70
0 Ops.CONST dtypes.weakint [] 1024
1 Ops.EXTERN dtypes.f16 [0] ParamArg(slot=6, dtype=dtypes.f16, device="CPU")
2 Ops.CONST dtypes.weakint [] 8
3 Ops.PARAM dtypes.f32 [2] ParamArg(slot=0, dtype=dtypes.f32)
4 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 1)
5 Ops.INDEX dtypes.f32 [3, 4]
6 Ops.CONST dtypes.weakint [] 512
7 Ops.PARAM dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32)
8 Ops.CONST dtypes.weakint [] 64
9 Ops.MUL dtypes.weakint [4, 8]
10 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 0)
11 Ops.ADD dtypes.weakint [9, 10]
12 Ops.INDEX dtypes.f32 [7, 11]
13 Ops.MUL dtypes.f32 [12, 12]
14 Ops.REDUCE dtypes.f32 [13, 10] (Ops.ADD, 0)
15 Ops.CONST dtypes.weakfloat [] 0.015625
16 Ops.MUL dtypes.f32 [14, 15]
17 Ops.CONST dtypes.weakfloat [] 1e-05
18 Ops.ADD dtypes.f32 [16, 17]
19 Ops.SQRT dtypes.f32 [18]
20 Ops.RECIP dtypes.f32 [19]
21 Ops.STORE dtypes.void [5, 20]
22 Ops.END dtypes.void [21, 4]
23 Ops.SINK dtypes.void [22] KernelInfo()
24 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=78, dtype=dtypes.f32, device="CPU")
25 Ops.PARAM dtypes.f32 [6] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
26 Ops.CALL dtypes.void [23, 24, 25] CallInfo()
27 Ops.PARAM dtypes.f32 [6] ParamArg(slot=0, dtype=dtypes.f32)
28 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 2)
29 Ops.ADD dtypes.weakint [9, 28]
30 Ops.INDEX dtypes.f32 [27, 29]
31 Ops.PARAM dtypes.f32 [2] ParamArg(slot=2, dtype=dtypes.f32)
32 Ops.INDEX dtypes.f32 [31, 4]
33 Ops.MUL dtypes.f32 [12, 32]
34 Ops.PARAM dtypes.f32 [8] ParamArg(slot=3, dtype=dtypes.f32)
35 Ops.INDEX dtypes.f32 [34, 10]
36 Ops.MUL dtypes.f32 [33, 35]
37 Ops.CONST dtypes.weakint [] 4096
38 Ops.PARAM dtypes.f32 [37] ParamArg(slot=4, dtype=dtypes.f32)
39 Ops.MUL dtypes.weakint [28, 8]
40 Ops.ADD dtypes.weakint [39, 10]
41 Ops.INDEX dtypes.f32 [38, 40]
42 Ops.MUL dtypes.f32 [36, 41]
43 Ops.REDUCE dtypes.f32 [42, 10] (Ops.ADD, 0)
44 Ops.PARAM dtypes.f32 [8] ParamArg(slot=5, dtype=dtypes.f32)
45 Ops.INDEX dtypes.f32 [44, 28]
46 Ops.ADD dtypes.f32 [43, 45]
47 Ops.STORE dtypes.void [30, 46]
48 Ops.END dtypes.void [47, 4, 28]
49 Ops.SINK dtypes.void [48] KernelInfo()
50 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=77, dtype=dtypes.f32, device="CPU")
51 Ops.PARAM dtypes.f32 [8] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
52 Ops.PARAM dtypes.f32 [37] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
53 Ops.PARAM dtypes.f32 [8] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
54 Ops.CALL dtypes.void [49, 50, 25, 24, 51, 52, 53] CallInfo()
55 Ops.CONST dtypes.weakint [] 256
56 Ops.PARAM dtypes.f32 [55] ParamArg(slot=0, dtype=dtypes.f32)
57 Ops.CONST dtypes.weakint [] 32
58 Ops.MUL dtypes.weakint [4, 57]
59 Ops.RANGE dtypes.weakint [57] (AxisType.WEAK, 2)
60 Ops.ADD dtypes.weakint [58, 59]
61 Ops.INDEX dtypes.f32 [56, 60]
62 Ops.CONST dtypes.weakint [] 2048
63 Ops.PARAM dtypes.f32 [62] ParamArg(slot=4, dtype=dtypes.f32)
64 Ops.MUL dtypes.weakint [59, 8]
65 Ops.ADD dtypes.weakint [64, 10]
66 Ops.INDEX dtypes.f32 [63, 65]
67 Ops.MUL dtypes.f32 [36, 66]
68 Ops.REDUCE dtypes.f32 [67, 10] (Ops.ADD, 0)
69 Ops.PARAM dtypes.f32 [57] ParamArg(slot=5, dtype=dtypes.f32)
70 Ops.INDEX dtypes.f32 [69, 59]
71 Ops.ADD dtypes.f32 [68, 70]
72 Ops.STORE dtypes.void [61, 71]
73 Ops.END dtypes.void [72, 4, 59]
74 Ops.SINK dtypes.void [73] KernelInfo()
75 Ops.ALLOC dtypes.f32 [55] ParamArg(slot=79, dtype=dtypes.f32, device="CPU")
76 Ops.PARAM dtypes.f32 [62] ParamArg(slot=6, dtype=dtypes.f32, device="CPU")
77 Ops.PARAM dtypes.f32 [57] ParamArg(slot=7, dtype=dtypes.f32, device="CPU")
78 Ops.CALL dtypes.void [74, 75, 25, 24, 51, 76, 77] CallInfo()
79 Ops.PARAM dtypes.f16 [0] ParamArg(slot=0, dtype=dtypes.f16)
80 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 3)
81 Ops.CONST dtypes.weakint [] 16
82 Ops.MUL dtypes.weakint [80, 81]
83 Ops.RANGE dtypes.weakint [81] (AxisType.WEAK, 4)
84 Ops.ADD dtypes.weakint [82, 83]
85 Ops.CONST dtypes.weakint [] 2
86 Ops.RANGE dtypes.weakint [85] (AxisType.WEAK, 2)
87 Ops.MUL dtypes.weakint [86, 55]
88 Ops.ADD dtypes.weakint [84, 87]
89 Ops.RANGE dtypes.weakint [85] (AxisType.WEAK, 1)
90 Ops.MUL dtypes.weakint [89, 6]
91 Ops.ADD dtypes.weakint [88, 90]
92 Ops.INDEX dtypes.f16 [79, 91]
93 Ops.CONST dtypes.weakint [] 1
94 Ops.CMPLT dtypes.bool [89, 93]
95 Ops.CMPLT dtypes.bool [83, 2]
96 Ops.PARAM dtypes.f32 [55] ParamArg(slot=1, dtype=dtypes.f32)
97 Ops.MUL dtypes.weakint [86, 81]
98 Ops.MOD dtypes.weakint [83, 2]
99 Ops.ADD dtypes.weakint [97, 98]
100 Ops.MUL dtypes.weakint [80, 57]
101 Ops.ADD dtypes.weakint [99, 100]
102 Ops.INDEX dtypes.f32 [96, 101]
103 Ops.PARAM dtypes.f32 [55] ParamArg(slot=2, dtype=dtypes.f32)
104 Ops.ADD dtypes.weakint [82, 98]
105 Ops.INDEX dtypes.f32 [103, 104]
106 Ops.MUL dtypes.f32 [102, 105]
107 Ops.ADD dtypes.weakint [101, 2]
108 Ops.INDEX dtypes.f32 [96, 107]
109 Ops.ADD dtypes.weakint [98, 2]
110 Ops.ADD dtypes.weakint [82, 109]
111 Ops.INDEX dtypes.f32 [103, 110]
112 Ops.MUL dtypes.f32 [108, 111]
113 Ops.CONST dtypes.weakfloat [] -1.0
114 Ops.MUL dtypes.f32 [112, 113]
115 Ops.ADD dtypes.f32 [106, 114]
116 Ops.MUL dtypes.f32 [108, 105]
117 Ops.MUL dtypes.f32 [102, 111]
118 Ops.ADD dtypes.f32 [116, 117]
119 Ops.WHERE dtypes.f32 [95, 115, 118]
120 Ops.PARAM dtypes.f32 [6] ParamArg(slot=3, dtype=dtypes.f32)
121 Ops.MUL dtypes.weakint [80, 8]
122 Ops.ADD dtypes.weakint [121, 10]
123 Ops.INDEX dtypes.f32 [120, 122]
124 Ops.PARAM dtypes.f32 [2] ParamArg(slot=4, dtype=dtypes.f32)
125 Ops.INDEX dtypes.f32 [124, 80]
126 Ops.MUL dtypes.f32 [123, 125]
127 Ops.INDEX dtypes.f32 [44, 10]
128 Ops.MUL dtypes.f32 [126, 127]
129 Ops.PARAM dtypes.f32 [62] ParamArg(slot=6, dtype=dtypes.f32)
130 Ops.ADD dtypes.weakint [97, 83]
131 Ops.MUL dtypes.weakint [130, 8]
132 Ops.ADD dtypes.weakint [131, 10]
133 Ops.INDEX dtypes.f32 [129, 132]
134 Ops.MUL dtypes.f32 [128, 133]
135 Ops.REDUCE dtypes.f32 [134, 10] (Ops.ADD, 0)
136 Ops.PARAM dtypes.f32 [57] ParamArg(slot=7, dtype=dtypes.f32)
137 Ops.INDEX dtypes.f32 [136, 130]
138 Ops.ADD dtypes.f32 [135, 137]
139 Ops.WHERE dtypes.f32 [94, 119, 138]
140 Ops.CAST dtypes.f16 [139] dtypes.f16
141 Ops.STORE dtypes.void [92, 140]
142 Ops.END dtypes.void [141, 89, 86, 80, 83]
143 Ops.SINK dtypes.void [142] KernelInfo()
144 Ops.PARAM dtypes.f16 [0] ParamArg(slot=5, dtype=dtypes.f16, device="CPU")
145 Ops.PARAM dtypes.f32 [55] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
146 Ops.PARAM dtypes.f32 [62] ParamArg(slot=8, dtype=dtypes.f32, device="CPU")
147 Ops.PARAM dtypes.f32 [57] ParamArg(slot=9, dtype=dtypes.f32, device="CPU")
148 Ops.CALL dtypes.void [143, 144, 75, 145, 25, 24, 51, 146, 147] CallInfo()
149 Ops.CONST dtypes.weakint [] 288
150 Ops.PARAM dtypes.f32 [149] ParamArg(slot=0, dtype=dtypes.f32)
151 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 2)
152 Ops.CONST dtypes.weakint [] 9
153 Ops.MUL dtypes.weakint [151, 152]
154 Ops.RANGE dtypes.weakint [152] (AxisType.WEAK, 3)
155 Ops.ADD dtypes.weakint [153, 154]
156 Ops.CONST dtypes.weakint [] 4
157 Ops.RANGE dtypes.weakint [156] (AxisType.WEAK, 1)
158 Ops.CONST dtypes.weakint [] 72
159 Ops.MUL dtypes.weakint [157, 158]
160 Ops.ADD dtypes.weakint [155, 159]
161 Ops.INDEX dtypes.f32 [150, 160]
162 Ops.RANGE dtypes.weakint [81] (AxisType.WEAK, 0)
163 Ops.CMPLT dtypes.bool [162, 2]
164 Ops.MUL dtypes.weakint [157, 81]
165 Ops.MOD dtypes.weakint [162, 2]
166 Ops.ADD dtypes.weakint [164, 165]
167 Ops.MUL dtypes.weakint [151, 8]
168 Ops.ADD dtypes.weakint [166, 167]
169 Ops.INDEX dtypes.f32 [7, 168]
170 Ops.MUL dtypes.weakint [151, 81]
171 Ops.ADD dtypes.weakint [170, 165]
172 Ops.INDEX dtypes.f32 [103, 171]
173 Ops.MUL dtypes.f32 [169, 172]
174 Ops.ADD dtypes.weakint [168, 2]
175 Ops.INDEX dtypes.f32 [7, 174]
176 Ops.ADD dtypes.weakint [165, 2]
177 Ops.ADD dtypes.weakint [170, 176]
178 Ops.INDEX dtypes.f32 [103, 177]
179 Ops.MUL dtypes.f32 [175, 178]
180 Ops.MUL dtypes.f32 [179, 113]
181 Ops.ADD dtypes.f32 [173, 180]
182 Ops.MUL dtypes.f32 [175, 172]
183 Ops.MUL dtypes.f32 [169, 178]
184 Ops.ADD dtypes.f32 [182, 183]
185 Ops.WHERE dtypes.f32 [163, 181, 184]
186 Ops.CMPLT dtypes.bool [154, 2]
187 Ops.PARAM dtypes.f16 [0] ParamArg(slot=3, dtype=dtypes.f16)
188 Ops.CONST dtypes.bool [] Invalid
189 Ops.WHERE dtypes.weakint [186, 154, 188]
190 Ops.MUL dtypes.weakint [189, 81]
191 Ops.ADD dtypes.weakint [190, 162]
192 Ops.DIV dtypes.weakint [157, 85]
193 Ops.MUL dtypes.weakint [192, 55]
194 Ops.ADD dtypes.weakint [191, 193]
195 Ops.CONST dtypes.weakint [] 0
196 Ops.MUL dtypes.weakint [195, 6]
197 Ops.ADD dtypes.weakint [194, 196]
198 Ops.INDEX dtypes.f16 [187, 197]
199 Ops.CONST dtypes.weakfloat [] 0.0
200 Ops.WHERE dtypes.f16 [186, 198, 199]
201 Ops.WHERE dtypes.f16 [186, 200, 199]
202 Ops.CAST dtypes.f32 [201] dtypes.f32
203 Ops.MUL dtypes.f32 [185, 202]
204 Ops.REDUCE dtypes.f32 [203, 162] (Ops.ADD, 0)
205 Ops.CONST dtypes.weakfloat [] 0.25
206 Ops.MUL dtypes.f32 [204, 205]
207 Ops.CAST dtypes.i32 [151] dtypes.i32
208 Ops.CONST dtypes.weakint [] -1
209 Ops.MUL dtypes.weakint [154, 208]
210 Ops.CONST dtypes.weakint [] 7
211 Ops.ADD dtypes.weakint [209, 210]
212 Ops.MAX dtypes.weakint [211, 195]
213 Ops.MUL dtypes.weakint [212, 208]
214 Ops.CONST dtypes.weakint [] 15
215 Ops.ADD dtypes.weakint [209, 214]
216 Ops.XOR dtypes.weakint [215, 208]
217 Ops.CONST dtypes.weakint [] -9
218 Ops.MAX dtypes.weakint [216, 217]
219 Ops.XOR dtypes.weakint [218, 208]
220 Ops.ADD dtypes.weakint [213, 219]
221 Ops.CAST dtypes.i32 [220] dtypes.i32
222 Ops.ADD dtypes.i32 [221, 208]
223 Ops.CMPLT dtypes.bool [207, 222]
224 Ops.CONST dtypes.bool [] False
225 Ops.CMPEQ dtypes.bool [223, 224]
226 Ops.CONST dtypes.weakint [] -8
227 Ops.ADD dtypes.i32 [207, 226]
228 Ops.CMPLT dtypes.bool [227, 222]
229 Ops.AND dtypes.bool [225, 228]
230 Ops.CONST dtypes.weakfloat [] -inf
231 Ops.WHERE dtypes.weakfloat [229, 199, 230]
232 Ops.CAST dtypes.f32 [231] dtypes.f32
233 Ops.PARAM dtypes.f32 [156] ParamArg(slot=4, dtype=dtypes.f32)
234 Ops.INDEX dtypes.f32 [233, 157]
235 Ops.WHERE dtypes.f32 [186, 232, 234]
236 Ops.ADD dtypes.f32 [206, 235]
237 Ops.STORE dtypes.void [161, 236]
238 Ops.END dtypes.void [237, 157, 151, 154]
239 Ops.SINK dtypes.void [238] KernelInfo()
240 Ops.ALLOC dtypes.f32 [149] ParamArg(slot=76, dtype=dtypes.f32, device="CPU")
241 Ops.PARAM dtypes.f32 [156] ParamArg(slot=10, dtype=dtypes.f32, device="CPU")
242 Ops.CALL dtypes.void [239, 240, 50, 145, 144, 241] CallInfo()
243 Ops.PARAM dtypes.f32 [57] ParamArg(slot=0, dtype=dtypes.f32)
244 Ops.MUL dtypes.weakint [157, 2]
245 Ops.ADD dtypes.weakint [244, 151]
246 Ops.INDEX dtypes.f32 [243, 245]
247 Ops.PARAM dtypes.f32 [149] ParamArg(slot=1, dtype=dtypes.f32)
248 Ops.RANGE dtypes.weakint [152] (AxisType.WEAK, 0)
249 Ops.ADD dtypes.weakint [153, 248]
250 Ops.ADD dtypes.weakint [249, 159]
251 Ops.INDEX dtypes.f32 [247, 250]
252 Ops.REDUCE dtypes.f32 [251, 248] (Ops.MAX, 0)
253 Ops.MUL dtypes.f32 [252, 113]
254 Ops.STORE dtypes.void [246, 253]
255 Ops.END dtypes.void [254, 157, 151]
256 Ops.SINK dtypes.void [255] KernelInfo()
257 Ops.ALLOC dtypes.f32 [57] ParamArg(slot=80, dtype=dtypes.f32, device="CPU")
258 Ops.CALL dtypes.void [256, 257, 240] CallInfo()
259 Ops.PARAM dtypes.f32 [57] ParamArg(slot=2, dtype=dtypes.f32)
260 Ops.INDEX dtypes.f32 [259, 245]
261 Ops.ADD dtypes.f32 [251, 260]
262 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
263 Ops.MUL dtypes.f32 [261, 262]
264 Ops.EXP2 dtypes.f32 [263]
265 Ops.REDUCE dtypes.f32 [264, 248] (Ops.ADD, 0)
266 Ops.RECIP dtypes.f32 [265]
267 Ops.STORE dtypes.void [246, 266]
268 Ops.END dtypes.void [267, 157, 151]
269 Ops.SINK dtypes.void [268] KernelInfo()
270 Ops.ALLOC dtypes.f32 [57] ParamArg(slot=81, dtype=dtypes.f32, device="CPU")
271 Ops.CALL dtypes.void [269, 270, 240, 257] CallInfo()
272 Ops.RANGE dtypes.weakint [81] (AxisType.WEAK, 3)
273 Ops.ADD dtypes.weakint [170, 272]
274 Ops.CONST dtypes.weakint [] 128
275 Ops.MUL dtypes.weakint [157, 274]
276 Ops.ADD dtypes.weakint [273, 275]
277 Ops.INDEX dtypes.f32 [27, 276]
278 Ops.PARAM dtypes.f32 [57] ParamArg(slot=3, dtype=dtypes.f32)
279 Ops.INDEX dtypes.f32 [278, 245]
280 Ops.MUL dtypes.f32 [264, 279]
281 Ops.CMPLT dtypes.bool [248, 2]
282 Ops.PARAM dtypes.f16 [0] ParamArg(slot=4, dtype=dtypes.f16)
283 Ops.WHERE dtypes.weakint [281, 248, 188]
284 Ops.MUL dtypes.weakint [283, 81]
285 Ops.ADD dtypes.weakint [284, 272]
286 Ops.ADD dtypes.weakint [285, 193]
287 Ops.MUL dtypes.weakint [93, 6]
288 Ops.ADD dtypes.weakint [286, 287]
289 Ops.INDEX dtypes.f16 [282, 288]
290 Ops.WHERE dtypes.f16 [281, 289, 199]
291 Ops.WHERE dtypes.f16 [281, 290, 199]
292 Ops.CAST dtypes.f32 [291] dtypes.f32
293 Ops.MUL dtypes.f32 [280, 292]
294 Ops.REDUCE dtypes.f32 [293, 248] (Ops.ADD, 0)
295 Ops.STORE dtypes.void [277, 294]
296 Ops.END dtypes.void [295, 157, 151, 272]
297 Ops.SINK dtypes.void [296] KernelInfo()
298 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=75, dtype=dtypes.f32, device="CPU")
299 Ops.CALL dtypes.void [297, 298, 240, 257, 270, 144] CallInfo()
300 Ops.INDEX dtypes.f32 [7, 29]
301 Ops.PARAM dtypes.f32 [6] ParamArg(slot=2, dtype=dtypes.f32)
302 Ops.MUL dtypes.weakint [4, 81]
303 Ops.MOD dtypes.weakint [10, 81]
304 Ops.ADD dtypes.weakint [302, 303]
305 Ops.DIV dtypes.weakint [10, 81]
306 Ops.MUL dtypes.weakint [305, 274]
307 Ops.ADD dtypes.weakint [304, 306]
308 Ops.INDEX dtypes.f32 [301, 307]
309 Ops.PARAM dtypes.f32 [37] ParamArg(slot=3, dtype=dtypes.f32)
310 Ops.INDEX dtypes.f32 [309, 40]
311 Ops.MUL dtypes.f32 [308, 310]
312 Ops.REDUCE dtypes.f32 [311, 10] (Ops.ADD, 0)
313 Ops.PARAM dtypes.f32 [8] ParamArg(slot=4, dtype=dtypes.f32)
314 Ops.INDEX dtypes.f32 [313, 28]
315 Ops.ADD dtypes.f32 [312, 314]
316 Ops.ADD dtypes.f32 [300, 315]
317 Ops.STORE dtypes.void [30, 316]
318 Ops.END dtypes.void [317, 4, 28]
319 Ops.SINK dtypes.void [318] KernelInfo()
320 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=74, dtype=dtypes.f32, device="CPU")
321 Ops.PARAM dtypes.f32 [37] ParamArg(slot=11, dtype=dtypes.f32, device="CPU")
322 Ops.PARAM dtypes.f32 [8] ParamArg(slot=12, dtype=dtypes.f32, device="CPU")
323 Ops.CALL dtypes.void [319, 320, 25, 298, 321, 322] CallInfo()
324 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=83, dtype=dtypes.f32, device="CPU")
325 Ops.CALL dtypes.void [23, 324, 320] CallInfo()
326 Ops.MUL dtypes.weakint [4, 156]
327 Ops.RANGE dtypes.weakint [156] (AxisType.WEAK, 2)
328 Ops.ADD dtypes.weakint [326, 327]
329 Ops.INDEX dtypes.f32 [243, 328]
330 Ops.PARAM dtypes.f32 [55] ParamArg(slot=4, dtype=dtypes.f32)
331 Ops.MUL dtypes.weakint [327, 8]
332 Ops.ADD dtypes.weakint [331, 10]
333 Ops.INDEX dtypes.f32 [330, 332]
334 Ops.MUL dtypes.f32 [36, 333]
335 Ops.REDUCE dtypes.f32 [334, 10] (Ops.ADD, 0)
336 Ops.PARAM dtypes.f32 [156] ParamArg(slot=5, dtype=dtypes.f32)
337 Ops.INDEX dtypes.f32 [336, 327]
338 Ops.ADD dtypes.f32 [335, 337]
339 Ops.STORE dtypes.void [329, 338]
340 Ops.END dtypes.void [339, 4, 327]
341 Ops.SINK dtypes.void [340] KernelInfo()
342 Ops.ALLOC dtypes.f32 [57] ParamArg(slot=85, dtype=dtypes.f32, device="CPU")
343 Ops.PARAM dtypes.f32 [8] ParamArg(slot=13, dtype=dtypes.f32, device="CPU")
344 Ops.PARAM dtypes.f32 [55] ParamArg(slot=14, dtype=dtypes.f32, device="CPU")
345 Ops.PARAM dtypes.f32 [156] ParamArg(slot=15, dtype=dtypes.f32, device="CPU")
346 Ops.CALL dtypes.void [341, 342, 320, 324, 343, 344, 345] CallInfo()
347 Ops.PARAM dtypes.i32 [57] ParamArg(slot=0, dtype=dtypes.i32)
348 Ops.INDEX dtypes.i32 [347, 328]
349 Ops.PARAM dtypes.f32 [57] ParamArg(slot=1, dtype=dtypes.f32)
350 Ops.RANGE dtypes.weakint [156] (AxisType.WEAK, 0)
351 Ops.ADD dtypes.weakint [326, 350]
352 Ops.INDEX dtypes.f32 [349, 351]
353 Ops.INDEX dtypes.f32 [349, 328]
354 Ops.CMPLT dtypes.bool [352, 353]
355 Ops.CMPEQ dtypes.bool [353, 352]
356 Ops.CAST dtypes.i32 [327] dtypes.i32
357 Ops.CAST dtypes.i32 [350] dtypes.i32
358 Ops.CMPLT dtypes.bool [356, 357]
359 Ops.AND dtypes.bool [355, 358]
360 Ops.OR dtypes.bool [354, 359]
361 Ops.CAST dtypes.i32 [360] dtypes.i32
362 Ops.REDUCE dtypes.i32 [361, 350] (Ops.ADD, 0)
363 Ops.STORE dtypes.void [348, 362]
364 Ops.END dtypes.void [363, 4, 327]
365 Ops.SINK dtypes.void [364] KernelInfo()
366 Ops.ALLOC dtypes.i32 [57] ParamArg(slot=84, dtype=dtypes.i32, device="CPU")
367 Ops.CALL dtypes.void [365, 366, 342] CallInfo()
368 Ops.RANGE dtypes.weakint [85] (AxisType.WEAK, 3)
369 Ops.MUL dtypes.weakint [368, 57]
370 Ops.RANGE dtypes.weakint [57] (AxisType.WEAK, 4)
371 Ops.ADD dtypes.weakint [369, 370]
372 Ops.ADD dtypes.weakint [371, 167]
373 Ops.INDEX dtypes.f32 [27, 372]
374 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 1)
375 Ops.ADD dtypes.weakint [167, 374]
376 Ops.INDEX dtypes.f32 [7, 375]
377 Ops.INDEX dtypes.f32 [31, 151]
378 Ops.MUL dtypes.f32 [376, 377]
379 Ops.INDEX dtypes.f32 [34, 374]
380 Ops.MUL dtypes.f32 [378, 379]
381 Ops.PARAM dtypes.i32 [57] ParamArg(slot=4, dtype=dtypes.i32)
382 Ops.MUL dtypes.weakint [151, 156]
383 Ops.INDEX dtypes.i32 [381, 382]
384 Ops.ADD dtypes.weakint [368, 85]
385 Ops.CAST dtypes.i32 [384] dtypes.i32
386 Ops.CMPEQ dtypes.bool [383, 385]
387 Ops.ADD dtypes.weakint [382, 93]
388 Ops.INDEX dtypes.i32 [381, 387]
389 Ops.CMPEQ dtypes.bool [388, 385]
390 Ops.OR dtypes.bool [386, 389]
391 Ops.ADD dtypes.weakint [382, 85]
392 Ops.INDEX dtypes.i32 [381, 391]
393 Ops.CMPEQ dtypes.bool [392, 385]
394 Ops.OR dtypes.bool [390, 393]
395 Ops.CONST dtypes.weakint [] 3
396 Ops.ADD dtypes.weakint [382, 395]
397 Ops.INDEX dtypes.i32 [381, 396]
398 Ops.CMPEQ dtypes.bool [397, 385]
399 Ops.OR dtypes.bool [394, 398]
400 Ops.CONST dtypes.weakfloat [] 3.0
401 Ops.CONST dtypes.weakfloat [] 2.0
402 Ops.CONST dtypes.weakfloat [] 1.0
403 Ops.CAST dtypes.f32 [402] dtypes.f32
404 Ops.CAST dtypes.f32 [199] dtypes.f32
405 Ops.WHERE dtypes.f32 [389, 403, 404]
406 Ops.WHERE dtypes.f32 [393, 401, 405]
407 Ops.WHERE dtypes.f32 [398, 400, 406]
408 Ops.WHERE dtypes.f32 [399, 407, 199]
409 Ops.CAST dtypes.i32 [408] dtypes.i32
410 Ops.CMPEQ dtypes.bool [409, 357]
411 Ops.CONST dtypes.weakint [] 8192
412 Ops.PARAM dtypes.f32 [411] ParamArg(slot=5, dtype=dtypes.f32)
413 Ops.MUL dtypes.weakint [370, 8]
414 Ops.ADD dtypes.weakint [413, 374]
415 Ops.MUL dtypes.weakint [350, 62]
416 Ops.ADD dtypes.weakint [414, 415]
417 Ops.INDEX dtypes.f32 [412, 416]
418 Ops.WHERE dtypes.f32 [410, 417, 199]
419 Ops.REDUCE dtypes.f32 [418, 350] (Ops.ADD, 0)
420 Ops.MUL dtypes.f32 [380, 419]
421 Ops.REDUCE dtypes.f32 [420, 374] (Ops.ADD, 0)
422 Ops.STORE dtypes.void [373, 421]
423 Ops.END dtypes.void [422, 151, 368, 370]
424 Ops.SINK dtypes.void [423] KernelInfo()
425 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=71, dtype=dtypes.f32, device="CPU")
426 Ops.PARAM dtypes.f32 [411] ParamArg(slot=16, dtype=dtypes.f32, device="CPU")
427 Ops.CALL dtypes.void [424, 425, 320, 324, 343, 366, 426] CallInfo()
428 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=73, dtype=dtypes.f32, device="CPU")
429 Ops.PARAM dtypes.f32 [411] ParamArg(slot=18, dtype=dtypes.f32, device="CPU")
430 Ops.CALL dtypes.void [424, 428, 320, 324, 343, 366, 429] CallInfo()
431 Ops.PARAM dtypes.f32 [81] ParamArg(slot=0, dtype=dtypes.f32)
432 Ops.MUL dtypes.weakint [4, 85]
433 Ops.ADD dtypes.weakint [432, 86]
434 Ops.INDEX dtypes.f32 [431, 433]
435 Ops.PARAM dtypes.i32 [57] ParamArg(slot=1, dtype=dtypes.i32)
436 Ops.INDEX dtypes.i32 [435, 326]
437 Ops.ADD dtypes.weakint [86, 85]
438 Ops.CAST dtypes.i32 [437] dtypes.i32
439 Ops.CMPEQ dtypes.bool [436, 438]
440 Ops.ADD dtypes.weakint [326, 93]
441 Ops.INDEX dtypes.i32 [435, 440]
442 Ops.CMPEQ dtypes.bool [441, 438]
443 Ops.OR dtypes.bool [439, 442]
444 Ops.ADD dtypes.weakint [326, 85]
445 Ops.INDEX dtypes.i32 [435, 444]
446 Ops.CMPEQ dtypes.bool [445, 438]
447 Ops.OR dtypes.bool [443, 446]
448 Ops.ADD dtypes.weakint [326, 395]
449 Ops.INDEX dtypes.i32 [435, 448]
450 Ops.CMPEQ dtypes.bool [449, 438]
451 Ops.OR dtypes.bool [447, 450]
452 Ops.WHERE dtypes.f32 [442, 403, 404]
453 Ops.WHERE dtypes.f32 [446, 401, 452]
454 Ops.WHERE dtypes.f32 [450, 400, 453]
455 Ops.WHERE dtypes.f32 [451, 454, 199]
456 Ops.CAST dtypes.i32 [455] dtypes.i32
457 Ops.CMPEQ dtypes.bool [456, 357]
458 Ops.INDEX dtypes.f32 [259, 351]
459 Ops.WHERE dtypes.f32 [457, 458, 199]
460 Ops.REDUCE dtypes.f32 [459, 350] (Ops.ADD, 0)
461 Ops.STORE dtypes.void [434, 460]
462 Ops.END dtypes.void [461, 4, 86]
463 Ops.SINK dtypes.void [462] KernelInfo()
464 Ops.ALLOC dtypes.f32 [81] ParamArg(slot=86, dtype=dtypes.f32, device="CPU")
465 Ops.CALL dtypes.void [463, 464, 366, 342] CallInfo()
466 Ops.MUL dtypes.weakint [86, 57]
467 Ops.RANGE dtypes.weakint [57] (AxisType.WEAK, 3)
468 Ops.ADD dtypes.weakint [466, 467]
469 Ops.ADD dtypes.weakint [468, 9]
470 Ops.INDEX dtypes.f32 [27, 469]
471 Ops.CONST dtypes.weakfloat [] 7.0
472 Ops.INDEX dtypes.f32 [7, 469]
473 Ops.PARAM dtypes.i32 [57] ParamArg(slot=2, dtype=dtypes.i32)
474 Ops.INDEX dtypes.i32 [473, 326]
475 Ops.CMPEQ dtypes.bool [474, 438]
476 Ops.INDEX dtypes.i32 [473, 440]
477 Ops.CMPEQ dtypes.bool [476, 438]
478 Ops.OR dtypes.bool [475, 477]
479 Ops.INDEX dtypes.i32 [473, 444]
480 Ops.CMPEQ dtypes.bool [479, 438]
481 Ops.OR dtypes.bool [478, 480]
482 Ops.INDEX dtypes.i32 [473, 448]
483 Ops.CMPEQ dtypes.bool [482, 438]
484 Ops.OR dtypes.bool [481, 483]
485 Ops.WHERE dtypes.f32 [477, 403, 404]
486 Ops.WHERE dtypes.f32 [480, 401, 485]
487 Ops.WHERE dtypes.f32 [483, 400, 486]
488 Ops.WHERE dtypes.f32 [484, 487, 199]
489 Ops.CAST dtypes.i32 [488] dtypes.i32
490 Ops.CMPEQ dtypes.bool [489, 357]
491 Ops.PARAM dtypes.f32 [274] ParamArg(slot=3, dtype=dtypes.f32)
492 Ops.MUL dtypes.weakint [350, 57]
493 Ops.ADD dtypes.weakint [492, 467]
494 Ops.INDEX dtypes.f32 [491, 493]
495 Ops.WHERE dtypes.f32 [490, 494, 199]
496 Ops.REDUCE dtypes.f32 [495, 350] (Ops.ADD, 0)
497 Ops.ADD dtypes.f32 [472, 496]
498 Ops.CMPLT dtypes.bool [471, 497]
499 Ops.WHERE dtypes.f32 [498, 471, 497]
500 Ops.STORE dtypes.void [470, 499]
501 Ops.END dtypes.void [500, 4, 86, 467]
502 Ops.SINK dtypes.void [501] KernelInfo()
503 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=82, dtype=dtypes.f32, device="CPU")
504 Ops.PARAM dtypes.f32 [274] ParamArg(slot=17, dtype=dtypes.f32, device="CPU")
505 Ops.CALL dtypes.void [502, 503, 425, 366, 504] CallInfo()
506 Ops.PARAM dtypes.f32 [81] ParamArg(slot=1, dtype=dtypes.f32)
507 Ops.RANGE dtypes.weakint [85] (AxisType.WEAK, 0)
508 Ops.ADD dtypes.weakint [432, 507]
509 Ops.INDEX dtypes.f32 [506, 508]
510 Ops.REDUCE dtypes.f32 [509, 507] (Ops.MAX, 0)
511 Ops.MUL dtypes.f32 [510, 113]
512 Ops.STORE dtypes.void [5, 511]
513 Ops.END dtypes.void [512, 4]
514 Ops.SINK dtypes.void [513] KernelInfo()
515 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=87, dtype=dtypes.f32, device="CPU")
516 Ops.CALL dtypes.void [514, 515, 464] CallInfo()
517 Ops.MUL dtypes.weakint [89, 57]
518 Ops.ADD dtypes.weakint [517, 59]
519 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
520 Ops.MUL dtypes.weakint [519, 8]
521 Ops.ADD dtypes.weakint [518, 520]
522 Ops.INDEX dtypes.f32 [27, 521]
523 Ops.INDEX dtypes.f32 [7, 521]
524 Ops.CONST dtypes.weakfloat [] -2.4554669595930156
525 Ops.MUL dtypes.f32 [523, 524]
526 Ops.EXP2 dtypes.f32 [525]
527 Ops.ADD dtypes.f32 [402, 526]
528 Ops.RECIP dtypes.f32 [527]
529 Ops.STORE dtypes.void [522, 528]
530 Ops.END dtypes.void [529, 519, 89, 59]
531 Ops.SINK dtypes.void [530] KernelInfo()
532 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=72, dtype=dtypes.f32, device="CPU")
533 Ops.CALL dtypes.void [531, 532, 503] CallInfo()
534 Ops.ADD dtypes.f32 [509, 32]
535 Ops.MUL dtypes.f32 [534, 262]
536 Ops.EXP2 dtypes.f32 [535]
537 Ops.REDUCE dtypes.f32 [536, 507] (Ops.ADD, 0)
538 Ops.RECIP dtypes.f32 [537]
539 Ops.STORE dtypes.void [5, 538]
540 Ops.END dtypes.void [539, 4]
541 Ops.SINK dtypes.void [540] KernelInfo()
542 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=88, dtype=dtypes.f32, device="CPU")
543 Ops.CALL dtypes.void [541, 542, 464, 515] CallInfo()
544 Ops.INDEX dtypes.f32 [301, 469]
545 Ops.MUL dtypes.f32 [472, 544]
546 Ops.INDEX dtypes.f32 [120, 469]
547 Ops.INDEX dtypes.i32 [381, 326]
548 Ops.CMPEQ dtypes.bool [547, 438]
549 Ops.INDEX dtypes.i32 [381, 440]
550 Ops.CMPEQ dtypes.bool [549, 438]
551 Ops.OR dtypes.bool [548, 550]
552 Ops.INDEX dtypes.i32 [381, 444]
553 Ops.CMPEQ dtypes.bool [552, 438]
554 Ops.OR dtypes.bool [551, 553]
555 Ops.INDEX dtypes.i32 [381, 448]
556 Ops.CMPEQ dtypes.bool [555, 438]
557 Ops.OR dtypes.bool [554, 556]
558 Ops.WHERE dtypes.f32 [550, 403, 404]
559 Ops.WHERE dtypes.f32 [553, 401, 558]
560 Ops.WHERE dtypes.f32 [556, 400, 559]
561 Ops.WHERE dtypes.f32 [557, 560, 199]
562 Ops.CAST dtypes.i32 [561] dtypes.i32
563 Ops.CMPEQ dtypes.bool [562, 357]
564 Ops.PARAM dtypes.f32 [274] ParamArg(slot=5, dtype=dtypes.f32)
565 Ops.INDEX dtypes.f32 [564, 493]
566 Ops.WHERE dtypes.f32 [563, 565, 199]
567 Ops.REDUCE dtypes.f32 [566, 350] (Ops.ADD, 0)
568 Ops.ADD dtypes.f32 [546, 567]
569 Ops.CONST dtypes.weakfloat [] -7.0
570 Ops.MAX dtypes.f32 [568, 569]
571 Ops.CMPLT dtypes.bool [471, 570]
572 Ops.WHERE dtypes.f32 [571, 471, 570]
573 Ops.ADD dtypes.f32 [572, 402]
574 Ops.MUL dtypes.f32 [545, 573]
575 Ops.STORE dtypes.void [470, 574]
576 Ops.END dtypes.void [575, 4, 86, 467]
577 Ops.SINK dtypes.void [576] KernelInfo()
578 Ops.ALLOC dtypes.f32 [6] ParamArg(slot=70, dtype=dtypes.f32, device="CPU")
579 Ops.PARAM dtypes.f32 [274] ParamArg(slot=19, dtype=dtypes.f32, device="CPU")
580 Ops.CALL dtypes.void [577, 578, 503, 532, 428, 366, 579] CallInfo()
581 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
582 Ops.MUL dtypes.weakint [368, 8]
583 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 4)
584 Ops.ADD dtypes.weakint [582, 583]
585 Ops.MUL dtypes.weakint [151, 274]
586 Ops.ADD dtypes.weakint [584, 585]
587 Ops.INDEX dtypes.f32 [581, 586]
588 Ops.RANGE dtypes.weakint [57] (AxisType.WEAK, 1)
589 Ops.ADD dtypes.weakint [369, 588]
590 Ops.ADD dtypes.weakint [589, 167]
591 Ops.INDEX dtypes.f32 [7, 590]
592 Ops.INDEX dtypes.i32 [473, 382]
593 Ops.CMPEQ dtypes.bool [592, 385]
594 Ops.INDEX dtypes.i32 [473, 387]
595 Ops.CMPEQ dtypes.bool [594, 385]
596 Ops.OR dtypes.bool [593, 595]
597 Ops.INDEX dtypes.i32 [473, 391]
598 Ops.CMPEQ dtypes.bool [597, 385]
599 Ops.OR dtypes.bool [596, 598]
600 Ops.INDEX dtypes.i32 [473, 396]
601 Ops.CMPEQ dtypes.bool [600, 385]
602 Ops.OR dtypes.bool [599, 601]
603 Ops.WHERE dtypes.f32 [595, 403, 404]
604 Ops.WHERE dtypes.f32 [598, 401, 603]
605 Ops.WHERE dtypes.f32 [601, 400, 604]
606 Ops.WHERE dtypes.f32 [602, 605, 199]
607 Ops.CAST dtypes.i32 [606] dtypes.i32
608 Ops.CMPEQ dtypes.bool [607, 357]
609 Ops.PARAM dtypes.f32 [411] ParamArg(slot=3, dtype=dtypes.f32)
610 Ops.MUL dtypes.weakint [583, 57]
611 Ops.ADD dtypes.weakint [610, 588]
612 Ops.ADD dtypes.weakint [611, 415]
613 Ops.INDEX dtypes.f32 [609, 612]
614 Ops.WHERE dtypes.f32 [608, 613, 199]
615 Ops.REDUCE dtypes.f32 [614, 350] (Ops.ADD, 0)
616 Ops.MUL dtypes.f32 [591, 615]
617 Ops.REDUCE dtypes.f32 [616, 588] (Ops.ADD, 0)
618 Ops.STORE dtypes.void [587, 617]
619 Ops.END dtypes.void [618, 151, 368, 583]
620 Ops.SINK dtypes.void [619] KernelInfo()
621 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=69, dtype=dtypes.f32, device="CPU")
622 Ops.PARAM dtypes.f32 [411] ParamArg(slot=20, dtype=dtypes.f32, device="CPU")
623 Ops.CALL dtypes.void [620, 621, 578, 366, 622] CallInfo()
624 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 3)
625 Ops.ADD dtypes.weakint [167, 624]
626 Ops.INDEX dtypes.f32 [27, 625]
627 Ops.INDEX dtypes.f32 [7, 625]
628 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
629 Ops.MUL dtypes.weakint [89, 8]
630 Ops.ADD dtypes.weakint [629, 624]
631 Ops.ADD dtypes.weakint [630, 585]
632 Ops.INDEX dtypes.f32 [628, 631]
633 Ops.PARAM dtypes.i32 [57] ParamArg(slot=3, dtype=dtypes.i32)
634 Ops.INDEX dtypes.i32 [633, 382]
635 Ops.ADD dtypes.weakint [89, 85]
636 Ops.CAST dtypes.i32 [635] dtypes.i32
637 Ops.CMPEQ dtypes.bool [634, 636]
638 Ops.INDEX dtypes.i32 [633, 387]
639 Ops.CMPEQ dtypes.bool [638, 636]
640 Ops.OR dtypes.bool [637, 639]
641 Ops.INDEX dtypes.i32 [633, 391]
642 Ops.CMPEQ dtypes.bool [641, 636]
643 Ops.OR dtypes.bool [640, 642]
644 Ops.INDEX dtypes.i32 [633, 396]
645 Ops.CMPEQ dtypes.bool [644, 636]
646 Ops.OR dtypes.bool [643, 645]
647 Ops.WHERE dtypes.f32 [639, 403, 404]
648 Ops.WHERE dtypes.f32 [642, 401, 647]
649 Ops.WHERE dtypes.f32 [645, 400, 648]
650 Ops.WHERE dtypes.f32 [646, 649, 199]
651 Ops.CAST dtypes.i32 [650] dtypes.i32
652 Ops.CMPEQ dtypes.bool [651, 357]
653 Ops.MUL dtypes.weakint [350, 8]
654 Ops.ADD dtypes.weakint [653, 624]
655 Ops.INDEX dtypes.f32 [330, 654]
656 Ops.WHERE dtypes.f32 [652, 655, 199]
657 Ops.REDUCE dtypes.f32 [656, 350] (Ops.ADD, 0)
658 Ops.ADD dtypes.f32 [632, 657]
659 Ops.PARAM dtypes.f32 [81] ParamArg(slot=5, dtype=dtypes.f32)
660 Ops.MUL dtypes.weakint [151, 85]
661 Ops.ADD dtypes.weakint [660, 89]
662 Ops.INDEX dtypes.f32 [659, 661]
663 Ops.PARAM dtypes.f32 [2] ParamArg(slot=6, dtype=dtypes.f32)
664 Ops.INDEX dtypes.f32 [663, 151]
665 Ops.ADD dtypes.f32 [662, 664]
666 Ops.MUL dtypes.f32 [665, 262]
667 Ops.EXP2 dtypes.f32 [666]
668 Ops.PARAM dtypes.f32 [2] ParamArg(slot=7, dtype=dtypes.f32)
669 Ops.INDEX dtypes.f32 [668, 151]
670 Ops.MUL dtypes.f32 [667, 669]
671 Ops.MUL dtypes.f32 [658, 670]
672 Ops.REDUCE dtypes.f32 [671, 89] (Ops.ADD, 0)
673 Ops.ADD dtypes.f32 [627, 672]
674 Ops.STORE dtypes.void [626, 673]
675 Ops.END dtypes.void [674, 151, 624]
676 Ops.SINK dtypes.void [675] KernelInfo()
677 Ops.PARAM dtypes.f32 [6] ParamArg(slot=22, dtype=dtypes.f32, device="CPU")
678 Ops.PARAM dtypes.f32 [55] ParamArg(slot=21, dtype=dtypes.f32, device="CPU")
679 Ops.CALL dtypes.void [676, 677, 320, 621, 366, 678, 464, 515, 542] CallInfo()
680 Ops.LINEAR dtypes.void [26, 54, 78, 148, 242, 258, 271, 299, 323, 325, 346, 367, 427, 430, 465, 505, 516, 533, 543, 580, 623, 679]
681 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
682 Ops.STACK dtypes.weakint [93, 2, 8]
683 Ops.RESHAPE dtypes.f32 [681, 682]
684 Ops.EXTERN dtypes.f32 [8] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
685 Ops.EXTERN dtypes.f32 [37] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
686 Ops.EXTERN dtypes.f32 [8] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
687 Ops.EXTERN dtypes.f32 [55] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
688 Ops.EXTERN dtypes.f32 [62] ParamArg(slot=7, dtype=dtypes.f32, device="CPU")
689 Ops.EXTERN dtypes.f32 [57] ParamArg(slot=8, dtype=dtypes.f32, device="CPU")
690 Ops.EXTERN dtypes.f32 [62] ParamArg(slot=9, dtype=dtypes.f32, device="CPU")
691 Ops.EXTERN dtypes.f32 [57] ParamArg(slot=10, dtype=dtypes.f32, device="CPU")
692 Ops.EXTERN dtypes.f32 [156] ParamArg(slot=11, dtype=dtypes.f32, device="CPU")
693 Ops.EXTERN dtypes.f32 [37] ParamArg(slot=12, dtype=dtypes.f32, device="CPU")
694 Ops.EXTERN dtypes.f32 [8] ParamArg(slot=13, dtype=dtypes.f32, device="CPU")
695 Ops.EXTERN dtypes.f32 [8] ParamArg(slot=14, dtype=dtypes.f32, device="CPU")
696 Ops.EXTERN dtypes.f32 [55] ParamArg(slot=15, dtype=dtypes.f32, device="CPU")
697 Ops.EXTERN dtypes.f32 [156] ParamArg(slot=16, dtype=dtypes.f32, device="CPU")
698 Ops.EXTERN dtypes.f32 [411] ParamArg(slot=17, dtype=dtypes.f32, device="CPU")
699 Ops.EXTERN dtypes.f32 [274] ParamArg(slot=18, dtype=dtypes.f32, device="CPU")
700 Ops.EXTERN dtypes.f32 [411] ParamArg(slot=19, dtype=dtypes.f32, device="CPU")
701 Ops.EXTERN dtypes.f32 [274] ParamArg(slot=20, dtype=dtypes.f32, device="CPU")
702 Ops.EXTERN dtypes.f32 [411] ParamArg(slot=21, dtype=dtypes.f32, device="CPU")
703 Ops.EXTERN dtypes.f32 [55] ParamArg(slot=22, dtype=dtypes.f32, device="CPU")
704 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
705 Ops.RESHAPE dtypes.f32 [704, 682]
706 Ops.CALL dtypes.void [680, 683, 684, 685, 686, 687, 1, 688, 689, 690, 691, 692, 693, 694, 695, 696, 697, 698, 699, 700, 701, 702, 703, 705] CallInfo(precompile=True)
707 Ops.AFTER dtypes.f16 [1, 706]
708 Ops.AFTER dtypes.f32 [704, 706]
709 Ops.SINK dtypes.void [707, 708]

