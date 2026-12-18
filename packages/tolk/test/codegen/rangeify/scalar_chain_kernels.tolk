# tolk D163 golden=88e1425f3d007b1d1370b2fb5e9de789
0 Ops.CONST dtypes.weakint [] 2
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] 0
8 Ops.INDEX dtypes.f32 [6, 7]
9 Ops.PARAM dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32)
10 Ops.INDEX dtypes.f32 [9, 7]
11 Ops.MUL dtypes.f32 [8, 10]
12 Ops.PARAM dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32)
13 Ops.INDEX dtypes.f32 [12, 7]
14 Ops.ADD dtypes.f32 [11, 13]
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32)
16 Ops.INDEX dtypes.f32 [15, 3]
17 Ops.ADD dtypes.f32 [14, 16]
18 Ops.STORE dtypes.void [4, 17]
19 Ops.END dtypes.void [18, 3]
20 Ops.SINK dtypes.void [19] KernelInfo()
21 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
22 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
23 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
24 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
25 Ops.CALL dtypes.void [20, 1, 21, 22, 23, 24] CallInfo()
26 Ops.AFTER dtypes.f32 [1, 25]
27 Ops.CONST dtypes.weakint [] 3
28 Ops.EXTERN dtypes.f32 [27] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
29 Ops.PARAM dtypes.f32 [27] ParamArg(slot=0, dtype=dtypes.f32)
30 Ops.RANGE dtypes.weakint [27] (AxisType.WEAK, 0)
31 Ops.INDEX dtypes.f32 [29, 30]
32 Ops.PARAM dtypes.f32 [27] ParamArg(slot=2, dtype=dtypes.f32)
33 Ops.INDEX dtypes.f32 [32, 30]
34 Ops.ADD dtypes.f32 [8, 33]
35 Ops.STORE dtypes.void [31, 34]
36 Ops.END dtypes.void [35, 30]
37 Ops.SINK dtypes.void [36] KernelInfo()
38 Ops.ALLOC dtypes.f32 [5] ParamArg(slot=219, dtype=dtypes.f32, device="CPU")
39 Ops.PARAM dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32)
40 Ops.INDEX dtypes.f32 [39, 7]
41 Ops.MUL dtypes.f32 [14, 10]
42 Ops.ADD dtypes.f32 [41, 13]
43 Ops.STORE dtypes.void [40, 42]
44 Ops.SINK dtypes.void [43] KernelInfo()
45 Ops.CALL dtypes.void [44, 38, 21, 22, 23] CallInfo()
46 Ops.AFTER dtypes.f32 [38, 45]
47 Ops.EXTERN dtypes.f32 [27] ParamArg(slot=6, dtype=dtypes.f32, device="CPU")
48 Ops.CALL dtypes.void [37, 28, 46, 47] CallInfo()
49 Ops.AFTER dtypes.f32 [28, 48]
50 Ops.CONST dtypes.weakint [] 4
51 Ops.EXTERN dtypes.f32 [50] ParamArg(slot=7, dtype=dtypes.f32, device="CPU")
52 Ops.PARAM dtypes.f32 [50] ParamArg(slot=0, dtype=dtypes.f32)
53 Ops.RANGE dtypes.weakint [50] (AxisType.WEAK, 0)
54 Ops.INDEX dtypes.f32 [52, 53]
55 Ops.PARAM dtypes.f32 [50] ParamArg(slot=4, dtype=dtypes.f32)
56 Ops.INDEX dtypes.f32 [55, 53]
57 Ops.ADD dtypes.f32 [14, 56]
58 Ops.STORE dtypes.void [54, 57]
59 Ops.END dtypes.void [58, 53]
60 Ops.SINK dtypes.void [59] KernelInfo()
61 Ops.EXTERN dtypes.f32 [50] ParamArg(slot=8, dtype=dtypes.f32, device="CPU")
62 Ops.CALL dtypes.void [60, 51, 46, 22, 23, 61] CallInfo()
63 Ops.AFTER dtypes.f32 [51, 62]
64 Ops.CONST dtypes.weakint [] 5
65 Ops.EXTERN dtypes.f32 [64] ParamArg(slot=9, dtype=dtypes.f32, device="CPU")
66 Ops.PARAM dtypes.f32 [64] ParamArg(slot=0, dtype=dtypes.f32)
67 Ops.RANGE dtypes.weakint [64] (AxisType.WEAK, 0)
68 Ops.INDEX dtypes.f32 [66, 67]
69 Ops.PARAM dtypes.f32 [64] ParamArg(slot=4, dtype=dtypes.f32)
70 Ops.INDEX dtypes.f32 [69, 67]
71 Ops.ADD dtypes.f32 [42, 70]
72 Ops.STORE dtypes.void [68, 71]
73 Ops.END dtypes.void [72, 67]
74 Ops.SINK dtypes.void [73] KernelInfo()
75 Ops.EXTERN dtypes.f32 [64] ParamArg(slot=10, dtype=dtypes.f32, device="CPU")
76 Ops.CALL dtypes.void [74, 65, 46, 22, 23, 75] CallInfo()
77 Ops.AFTER dtypes.f32 [65, 76]
78 Ops.CONST dtypes.weakint [] 6
79 Ops.EXTERN dtypes.f32 [78] ParamArg(slot=11, dtype=dtypes.f32, device="CPU")
80 Ops.PARAM dtypes.f32 [78] ParamArg(slot=0, dtype=dtypes.f32)
81 Ops.RANGE dtypes.weakint [78] (AxisType.WEAK, 0)
82 Ops.INDEX dtypes.f32 [80, 81]
83 Ops.MUL dtypes.f32 [42, 10]
84 Ops.ADD dtypes.f32 [83, 13]
85 Ops.PARAM dtypes.f32 [78] ParamArg(slot=4, dtype=dtypes.f32)
86 Ops.INDEX dtypes.f32 [85, 81]
87 Ops.ADD dtypes.f32 [84, 86]
88 Ops.STORE dtypes.void [82, 87]
89 Ops.END dtypes.void [88, 81]
90 Ops.SINK dtypes.void [89] KernelInfo()
91 Ops.EXTERN dtypes.f32 [78] ParamArg(slot=12, dtype=dtypes.f32, device="CPU")
92 Ops.CALL dtypes.void [90, 79, 46, 22, 23, 91] CallInfo()
93 Ops.AFTER dtypes.f32 [79, 92]
94 Ops.CONST dtypes.weakint [] 7
95 Ops.EXTERN dtypes.f32 [94] ParamArg(slot=13, dtype=dtypes.f32, device="CPU")
96 Ops.PARAM dtypes.f32 [94] ParamArg(slot=0, dtype=dtypes.f32)
97 Ops.RANGE dtypes.weakint [94] (AxisType.WEAK, 0)
98 Ops.INDEX dtypes.f32 [96, 97]
99 Ops.MUL dtypes.f32 [84, 10]
100 Ops.ADD dtypes.f32 [99, 13]
101 Ops.PARAM dtypes.f32 [94] ParamArg(slot=4, dtype=dtypes.f32)
102 Ops.INDEX dtypes.f32 [101, 97]
103 Ops.ADD dtypes.f32 [100, 102]
104 Ops.STORE dtypes.void [98, 103]
105 Ops.END dtypes.void [104, 97]
106 Ops.SINK dtypes.void [105] KernelInfo()
107 Ops.EXTERN dtypes.f32 [94] ParamArg(slot=14, dtype=dtypes.f32, device="CPU")
108 Ops.CALL dtypes.void [106, 95, 46, 22, 23, 107] CallInfo()
109 Ops.AFTER dtypes.f32 [95, 108]
110 Ops.CONST dtypes.weakint [] 8
111 Ops.EXTERN dtypes.f32 [110] ParamArg(slot=15, dtype=dtypes.f32, device="CPU")
112 Ops.PARAM dtypes.f32 [110] ParamArg(slot=0, dtype=dtypes.f32)
113 Ops.RANGE dtypes.weakint [110] (AxisType.WEAK, 0)
114 Ops.INDEX dtypes.f32 [112, 113]
115 Ops.MUL dtypes.f32 [100, 10]
116 Ops.ADD dtypes.f32 [115, 13]
117 Ops.PARAM dtypes.f32 [110] ParamArg(slot=4, dtype=dtypes.f32)
118 Ops.INDEX dtypes.f32 [117, 113]
119 Ops.ADD dtypes.f32 [116, 118]
120 Ops.STORE dtypes.void [114, 119]
121 Ops.END dtypes.void [120, 113]
122 Ops.SINK dtypes.void [121] KernelInfo()
123 Ops.EXTERN dtypes.f32 [110] ParamArg(slot=16, dtype=dtypes.f32, device="CPU")
124 Ops.CALL dtypes.void [122, 111, 46, 22, 23, 123] CallInfo()
125 Ops.AFTER dtypes.f32 [111, 124]
126 Ops.CONST dtypes.weakint [] 9
127 Ops.EXTERN dtypes.f32 [126] ParamArg(slot=17, dtype=dtypes.f32, device="CPU")
128 Ops.PARAM dtypes.f32 [126] ParamArg(slot=0, dtype=dtypes.f32)
129 Ops.RANGE dtypes.weakint [126] (AxisType.WEAK, 0)
130 Ops.INDEX dtypes.f32 [128, 129]
131 Ops.MUL dtypes.f32 [116, 10]
132 Ops.ADD dtypes.f32 [131, 13]
133 Ops.PARAM dtypes.f32 [126] ParamArg(slot=4, dtype=dtypes.f32)
134 Ops.INDEX dtypes.f32 [133, 129]
135 Ops.ADD dtypes.f32 [132, 134]
136 Ops.STORE dtypes.void [130, 135]
137 Ops.END dtypes.void [136, 129]
138 Ops.SINK dtypes.void [137] KernelInfo()
139 Ops.EXTERN dtypes.f32 [126] ParamArg(slot=18, dtype=dtypes.f32, device="CPU")
140 Ops.CALL dtypes.void [138, 127, 46, 22, 23, 139] CallInfo()
141 Ops.AFTER dtypes.f32 [127, 140]
142 Ops.CONST dtypes.weakint [] 10
143 Ops.EXTERN dtypes.f32 [142] ParamArg(slot=19, dtype=dtypes.f32, device="CPU")
144 Ops.PARAM dtypes.f32 [142] ParamArg(slot=0, dtype=dtypes.f32)
145 Ops.RANGE dtypes.weakint [142] (AxisType.WEAK, 0)
146 Ops.INDEX dtypes.f32 [144, 145]
147 Ops.MUL dtypes.f32 [132, 10]
148 Ops.ADD dtypes.f32 [147, 13]
149 Ops.PARAM dtypes.f32 [142] ParamArg(slot=4, dtype=dtypes.f32)
150 Ops.INDEX dtypes.f32 [149, 145]
151 Ops.ADD dtypes.f32 [148, 150]
152 Ops.STORE dtypes.void [146, 151]
153 Ops.END dtypes.void [152, 145]
154 Ops.SINK dtypes.void [153] KernelInfo()
155 Ops.EXTERN dtypes.f32 [142] ParamArg(slot=20, dtype=dtypes.f32, device="CPU")
156 Ops.CALL dtypes.void [154, 143, 46, 22, 23, 155] CallInfo()
157 Ops.AFTER dtypes.f32 [143, 156]
158 Ops.CONST dtypes.weakint [] 11
159 Ops.EXTERN dtypes.f32 [158] ParamArg(slot=21, dtype=dtypes.f32, device="CPU")
160 Ops.PARAM dtypes.f32 [158] ParamArg(slot=0, dtype=dtypes.f32)
161 Ops.RANGE dtypes.weakint [158] (AxisType.WEAK, 0)
162 Ops.INDEX dtypes.f32 [160, 161]
163 Ops.MUL dtypes.f32 [148, 10]
164 Ops.ADD dtypes.f32 [163, 13]
165 Ops.PARAM dtypes.f32 [158] ParamArg(slot=4, dtype=dtypes.f32)
166 Ops.INDEX dtypes.f32 [165, 161]
167 Ops.ADD dtypes.f32 [164, 166]
168 Ops.STORE dtypes.void [162, 167]
169 Ops.END dtypes.void [168, 161]
170 Ops.SINK dtypes.void [169] KernelInfo()
171 Ops.EXTERN dtypes.f32 [158] ParamArg(slot=22, dtype=dtypes.f32, device="CPU")
172 Ops.CALL dtypes.void [170, 159, 46, 22, 23, 171] CallInfo()
173 Ops.AFTER dtypes.f32 [159, 172]
174 Ops.CONST dtypes.weakint [] 12
175 Ops.EXTERN dtypes.f32 [174] ParamArg(slot=23, dtype=dtypes.f32, device="CPU")
176 Ops.PARAM dtypes.f32 [174] ParamArg(slot=0, dtype=dtypes.f32)
177 Ops.RANGE dtypes.weakint [174] (AxisType.WEAK, 0)
178 Ops.INDEX dtypes.f32 [176, 177]
179 Ops.MUL dtypes.f32 [164, 10]
180 Ops.ADD dtypes.f32 [179, 13]
181 Ops.PARAM dtypes.f32 [174] ParamArg(slot=4, dtype=dtypes.f32)
182 Ops.INDEX dtypes.f32 [181, 177]
183 Ops.ADD dtypes.f32 [180, 182]
184 Ops.STORE dtypes.void [178, 183]
185 Ops.END dtypes.void [184, 177]
186 Ops.SINK dtypes.void [185] KernelInfo()
187 Ops.EXTERN dtypes.f32 [174] ParamArg(slot=24, dtype=dtypes.f32, device="CPU")
188 Ops.CALL dtypes.void [186, 175, 46, 22, 23, 187] CallInfo()
189 Ops.AFTER dtypes.f32 [175, 188]
190 Ops.CONST dtypes.weakint [] 13
191 Ops.EXTERN dtypes.f32 [190] ParamArg(slot=25, dtype=dtypes.f32, device="CPU")
192 Ops.PARAM dtypes.f32 [190] ParamArg(slot=0, dtype=dtypes.f32)
193 Ops.RANGE dtypes.weakint [190] (AxisType.WEAK, 0)
194 Ops.INDEX dtypes.f32 [192, 193]
195 Ops.MUL dtypes.f32 [180, 10]
196 Ops.ADD dtypes.f32 [195, 13]
197 Ops.PARAM dtypes.f32 [190] ParamArg(slot=4, dtype=dtypes.f32)
198 Ops.INDEX dtypes.f32 [197, 193]
199 Ops.ADD dtypes.f32 [196, 198]
200 Ops.STORE dtypes.void [194, 199]
201 Ops.END dtypes.void [200, 193]
202 Ops.SINK dtypes.void [201] KernelInfo()
203 Ops.EXTERN dtypes.f32 [190] ParamArg(slot=26, dtype=dtypes.f32, device="CPU")
204 Ops.CALL dtypes.void [202, 191, 46, 22, 23, 203] CallInfo()
205 Ops.AFTER dtypes.f32 [191, 204]
206 Ops.CONST dtypes.weakint [] 14
207 Ops.EXTERN dtypes.f32 [206] ParamArg(slot=27, dtype=dtypes.f32, device="CPU")
208 Ops.PARAM dtypes.f32 [206] ParamArg(slot=0, dtype=dtypes.f32)
209 Ops.RANGE dtypes.weakint [206] (AxisType.WEAK, 0)
210 Ops.INDEX dtypes.f32 [208, 209]
211 Ops.MUL dtypes.f32 [196, 10]
212 Ops.ADD dtypes.f32 [211, 13]
213 Ops.PARAM dtypes.f32 [206] ParamArg(slot=4, dtype=dtypes.f32)
214 Ops.INDEX dtypes.f32 [213, 209]
215 Ops.ADD dtypes.f32 [212, 214]
216 Ops.STORE dtypes.void [210, 215]
217 Ops.END dtypes.void [216, 209]
218 Ops.SINK dtypes.void [217] KernelInfo()
219 Ops.EXTERN dtypes.f32 [206] ParamArg(slot=28, dtype=dtypes.f32, device="CPU")
220 Ops.CALL dtypes.void [218, 207, 46, 22, 23, 219] CallInfo()
221 Ops.AFTER dtypes.f32 [207, 220]
222 Ops.CONST dtypes.weakint [] 15
223 Ops.EXTERN dtypes.f32 [222] ParamArg(slot=29, dtype=dtypes.f32, device="CPU")
224 Ops.PARAM dtypes.f32 [222] ParamArg(slot=0, dtype=dtypes.f32)
225 Ops.RANGE dtypes.weakint [222] (AxisType.WEAK, 0)
226 Ops.INDEX dtypes.f32 [224, 225]
227 Ops.MUL dtypes.f32 [212, 10]
228 Ops.ADD dtypes.f32 [227, 13]
229 Ops.PARAM dtypes.f32 [222] ParamArg(slot=4, dtype=dtypes.f32)
230 Ops.INDEX dtypes.f32 [229, 225]
231 Ops.ADD dtypes.f32 [228, 230]
232 Ops.STORE dtypes.void [226, 231]
233 Ops.END dtypes.void [232, 225]
234 Ops.SINK dtypes.void [233] KernelInfo()
235 Ops.EXTERN dtypes.f32 [222] ParamArg(slot=30, dtype=dtypes.f32, device="CPU")
236 Ops.CALL dtypes.void [234, 223, 46, 22, 23, 235] CallInfo()
237 Ops.AFTER dtypes.f32 [223, 236]
238 Ops.CONST dtypes.weakint [] 16
239 Ops.EXTERN dtypes.f32 [238] ParamArg(slot=31, dtype=dtypes.f32, device="CPU")
240 Ops.PARAM dtypes.f32 [238] ParamArg(slot=0, dtype=dtypes.f32)
241 Ops.RANGE dtypes.weakint [238] (AxisType.WEAK, 0)
242 Ops.INDEX dtypes.f32 [240, 241]
243 Ops.MUL dtypes.f32 [228, 10]
244 Ops.ADD dtypes.f32 [243, 13]
245 Ops.PARAM dtypes.f32 [238] ParamArg(slot=4, dtype=dtypes.f32)
246 Ops.INDEX dtypes.f32 [245, 241]
247 Ops.ADD dtypes.f32 [244, 246]
248 Ops.STORE dtypes.void [242, 247]
249 Ops.END dtypes.void [248, 241]
250 Ops.SINK dtypes.void [249] KernelInfo()
251 Ops.EXTERN dtypes.f32 [238] ParamArg(slot=32, dtype=dtypes.f32, device="CPU")
252 Ops.CALL dtypes.void [250, 239, 46, 22, 23, 251] CallInfo()
253 Ops.AFTER dtypes.f32 [239, 252]
254 Ops.CONST dtypes.weakint [] 17
255 Ops.EXTERN dtypes.f32 [254] ParamArg(slot=33, dtype=dtypes.f32, device="CPU")
256 Ops.PARAM dtypes.f32 [254] ParamArg(slot=0, dtype=dtypes.f32)
257 Ops.RANGE dtypes.weakint [254] (AxisType.WEAK, 0)
258 Ops.INDEX dtypes.f32 [256, 257]
259 Ops.MUL dtypes.f32 [244, 10]
260 Ops.ADD dtypes.f32 [259, 13]
261 Ops.PARAM dtypes.f32 [254] ParamArg(slot=4, dtype=dtypes.f32)
262 Ops.INDEX dtypes.f32 [261, 257]
263 Ops.ADD dtypes.f32 [260, 262]
264 Ops.STORE dtypes.void [258, 263]
265 Ops.END dtypes.void [264, 257]
266 Ops.SINK dtypes.void [265] KernelInfo()
267 Ops.EXTERN dtypes.f32 [254] ParamArg(slot=34, dtype=dtypes.f32, device="CPU")
268 Ops.CALL dtypes.void [266, 255, 46, 22, 23, 267] CallInfo()
269 Ops.AFTER dtypes.f32 [255, 268]
270 Ops.CONST dtypes.weakint [] 18
271 Ops.EXTERN dtypes.f32 [270] ParamArg(slot=35, dtype=dtypes.f32, device="CPU")
272 Ops.PARAM dtypes.f32 [270] ParamArg(slot=0, dtype=dtypes.f32)
273 Ops.RANGE dtypes.weakint [270] (AxisType.WEAK, 0)
274 Ops.INDEX dtypes.f32 [272, 273]
275 Ops.MUL dtypes.f32 [260, 10]
276 Ops.ADD dtypes.f32 [275, 13]
277 Ops.PARAM dtypes.f32 [270] ParamArg(slot=4, dtype=dtypes.f32)
278 Ops.INDEX dtypes.f32 [277, 273]
279 Ops.ADD dtypes.f32 [276, 278]
280 Ops.STORE dtypes.void [274, 279]
281 Ops.END dtypes.void [280, 273]
282 Ops.SINK dtypes.void [281] KernelInfo()
283 Ops.EXTERN dtypes.f32 [270] ParamArg(slot=36, dtype=dtypes.f32, device="CPU")
284 Ops.CALL dtypes.void [282, 271, 46, 22, 23, 283] CallInfo()
285 Ops.AFTER dtypes.f32 [271, 284]
286 Ops.CONST dtypes.weakint [] 19
287 Ops.EXTERN dtypes.f32 [286] ParamArg(slot=37, dtype=dtypes.f32, device="CPU")
288 Ops.PARAM dtypes.f32 [286] ParamArg(slot=0, dtype=dtypes.f32)
289 Ops.RANGE dtypes.weakint [286] (AxisType.WEAK, 0)
290 Ops.INDEX dtypes.f32 [288, 289]
291 Ops.MUL dtypes.f32 [276, 10]
292 Ops.ADD dtypes.f32 [291, 13]
293 Ops.PARAM dtypes.f32 [286] ParamArg(slot=4, dtype=dtypes.f32)
294 Ops.INDEX dtypes.f32 [293, 289]
295 Ops.ADD dtypes.f32 [292, 294]
296 Ops.STORE dtypes.void [290, 295]
297 Ops.END dtypes.void [296, 289]
298 Ops.SINK dtypes.void [297] KernelInfo()
299 Ops.EXTERN dtypes.f32 [286] ParamArg(slot=38, dtype=dtypes.f32, device="CPU")
300 Ops.CALL dtypes.void [298, 287, 46, 22, 23, 299] CallInfo()
301 Ops.AFTER dtypes.f32 [287, 300]
302 Ops.CONST dtypes.weakint [] 20
303 Ops.EXTERN dtypes.f32 [302] ParamArg(slot=39, dtype=dtypes.f32, device="CPU")
304 Ops.PARAM dtypes.f32 [302] ParamArg(slot=0, dtype=dtypes.f32)
305 Ops.RANGE dtypes.weakint [302] (AxisType.WEAK, 0)
306 Ops.INDEX dtypes.f32 [304, 305]
307 Ops.MUL dtypes.f32 [292, 10]
308 Ops.ADD dtypes.f32 [307, 13]
309 Ops.PARAM dtypes.f32 [302] ParamArg(slot=4, dtype=dtypes.f32)
310 Ops.INDEX dtypes.f32 [309, 305]
311 Ops.ADD dtypes.f32 [308, 310]
312 Ops.STORE dtypes.void [306, 311]
313 Ops.END dtypes.void [312, 305]
314 Ops.SINK dtypes.void [313] KernelInfo()
315 Ops.EXTERN dtypes.f32 [302] ParamArg(slot=40, dtype=dtypes.f32, device="CPU")
316 Ops.CALL dtypes.void [314, 303, 46, 22, 23, 315] CallInfo()
317 Ops.AFTER dtypes.f32 [303, 316]
318 Ops.CONST dtypes.weakint [] 21
319 Ops.EXTERN dtypes.f32 [318] ParamArg(slot=41, dtype=dtypes.f32, device="CPU")
320 Ops.PARAM dtypes.f32 [318] ParamArg(slot=0, dtype=dtypes.f32)
321 Ops.RANGE dtypes.weakint [318] (AxisType.WEAK, 0)
322 Ops.INDEX dtypes.f32 [320, 321]
323 Ops.MUL dtypes.f32 [308, 10]
324 Ops.ADD dtypes.f32 [323, 13]
325 Ops.PARAM dtypes.f32 [318] ParamArg(slot=4, dtype=dtypes.f32)
326 Ops.INDEX dtypes.f32 [325, 321]
327 Ops.ADD dtypes.f32 [324, 326]
328 Ops.STORE dtypes.void [322, 327]
329 Ops.END dtypes.void [328, 321]
330 Ops.SINK dtypes.void [329] KernelInfo()
331 Ops.EXTERN dtypes.f32 [318] ParamArg(slot=42, dtype=dtypes.f32, device="CPU")
332 Ops.CALL dtypes.void [330, 319, 46, 22, 23, 331] CallInfo()
333 Ops.AFTER dtypes.f32 [319, 332]
334 Ops.CONST dtypes.weakint [] 22
335 Ops.EXTERN dtypes.f32 [334] ParamArg(slot=43, dtype=dtypes.f32, device="CPU")
336 Ops.PARAM dtypes.f32 [334] ParamArg(slot=0, dtype=dtypes.f32)
337 Ops.RANGE dtypes.weakint [334] (AxisType.WEAK, 0)
338 Ops.INDEX dtypes.f32 [336, 337]
339 Ops.PARAM dtypes.f32 [334] ParamArg(slot=2, dtype=dtypes.f32)
340 Ops.INDEX dtypes.f32 [339, 337]
341 Ops.ADD dtypes.f32 [8, 340]
342 Ops.STORE dtypes.void [338, 341]
343 Ops.END dtypes.void [342, 337]
344 Ops.SINK dtypes.void [343] KernelInfo()
345 Ops.ALLOC dtypes.f32 [5] ParamArg(slot=220, dtype=dtypes.f32, device="CPU")
346 Ops.MUL dtypes.f32 [324, 10]
347 Ops.ADD dtypes.f32 [346, 13]
348 Ops.STORE dtypes.void [40, 347]
349 Ops.SINK dtypes.void [348] KernelInfo()
350 Ops.CALL dtypes.void [349, 345, 46, 22, 23] CallInfo()
351 Ops.AFTER dtypes.f32 [345, 350]
352 Ops.EXTERN dtypes.f32 [334] ParamArg(slot=44, dtype=dtypes.f32, device="CPU")
353 Ops.CALL dtypes.void [344, 335, 351, 352] CallInfo()
354 Ops.AFTER dtypes.f32 [335, 353]
355 Ops.CONST dtypes.weakint [] 23
356 Ops.EXTERN dtypes.f32 [355] ParamArg(slot=45, dtype=dtypes.f32, device="CPU")
357 Ops.PARAM dtypes.f32 [355] ParamArg(slot=0, dtype=dtypes.f32)
358 Ops.RANGE dtypes.weakint [355] (AxisType.WEAK, 0)
359 Ops.INDEX dtypes.f32 [357, 358]
360 Ops.PARAM dtypes.f32 [355] ParamArg(slot=4, dtype=dtypes.f32)
361 Ops.INDEX dtypes.f32 [360, 358]
362 Ops.ADD dtypes.f32 [14, 361]
363 Ops.STORE dtypes.void [359, 362]
364 Ops.END dtypes.void [363, 358]
365 Ops.SINK dtypes.void [364] KernelInfo()
366 Ops.EXTERN dtypes.f32 [355] ParamArg(slot=46, dtype=dtypes.f32, device="CPU")
367 Ops.CALL dtypes.void [365, 356, 351, 22, 23, 366] CallInfo()
368 Ops.AFTER dtypes.f32 [356, 367]
369 Ops.CONST dtypes.weakint [] 24
370 Ops.EXTERN dtypes.f32 [369] ParamArg(slot=47, dtype=dtypes.f32, device="CPU")
371 Ops.PARAM dtypes.f32 [369] ParamArg(slot=0, dtype=dtypes.f32)
372 Ops.RANGE dtypes.weakint [369] (AxisType.WEAK, 0)
373 Ops.INDEX dtypes.f32 [371, 372]
374 Ops.PARAM dtypes.f32 [369] ParamArg(slot=4, dtype=dtypes.f32)
375 Ops.INDEX dtypes.f32 [374, 372]
376 Ops.ADD dtypes.f32 [42, 375]
377 Ops.STORE dtypes.void [373, 376]
378 Ops.END dtypes.void [377, 372]
379 Ops.SINK dtypes.void [378] KernelInfo()
380 Ops.EXTERN dtypes.f32 [369] ParamArg(slot=48, dtype=dtypes.f32, device="CPU")
381 Ops.CALL dtypes.void [379, 370, 351, 22, 23, 380] CallInfo()
382 Ops.AFTER dtypes.f32 [370, 381]
383 Ops.CONST dtypes.weakint [] 25
384 Ops.EXTERN dtypes.f32 [383] ParamArg(slot=49, dtype=dtypes.f32, device="CPU")
385 Ops.PARAM dtypes.f32 [383] ParamArg(slot=0, dtype=dtypes.f32)
386 Ops.RANGE dtypes.weakint [383] (AxisType.WEAK, 0)
387 Ops.INDEX dtypes.f32 [385, 386]
388 Ops.PARAM dtypes.f32 [383] ParamArg(slot=4, dtype=dtypes.f32)
389 Ops.INDEX dtypes.f32 [388, 386]
390 Ops.ADD dtypes.f32 [84, 389]
391 Ops.STORE dtypes.void [387, 390]
392 Ops.END dtypes.void [391, 386]
393 Ops.SINK dtypes.void [392] KernelInfo()
394 Ops.EXTERN dtypes.f32 [383] ParamArg(slot=50, dtype=dtypes.f32, device="CPU")
395 Ops.CALL dtypes.void [393, 384, 351, 22, 23, 394] CallInfo()
396 Ops.AFTER dtypes.f32 [384, 395]
397 Ops.CONST dtypes.weakint [] 26
398 Ops.EXTERN dtypes.f32 [397] ParamArg(slot=51, dtype=dtypes.f32, device="CPU")
399 Ops.PARAM dtypes.f32 [397] ParamArg(slot=0, dtype=dtypes.f32)
400 Ops.RANGE dtypes.weakint [397] (AxisType.WEAK, 0)
401 Ops.INDEX dtypes.f32 [399, 400]
402 Ops.PARAM dtypes.f32 [397] ParamArg(slot=4, dtype=dtypes.f32)
403 Ops.INDEX dtypes.f32 [402, 400]
404 Ops.ADD dtypes.f32 [100, 403]
405 Ops.STORE dtypes.void [401, 404]
406 Ops.END dtypes.void [405, 400]
407 Ops.SINK dtypes.void [406] KernelInfo()
408 Ops.EXTERN dtypes.f32 [397] ParamArg(slot=52, dtype=dtypes.f32, device="CPU")
409 Ops.CALL dtypes.void [407, 398, 351, 22, 23, 408] CallInfo()
410 Ops.AFTER dtypes.f32 [398, 409]
411 Ops.CONST dtypes.weakint [] 27
412 Ops.EXTERN dtypes.f32 [411] ParamArg(slot=53, dtype=dtypes.f32, device="CPU")
413 Ops.PARAM dtypes.f32 [411] ParamArg(slot=0, dtype=dtypes.f32)
414 Ops.RANGE dtypes.weakint [411] (AxisType.WEAK, 0)
415 Ops.INDEX dtypes.f32 [413, 414]
416 Ops.PARAM dtypes.f32 [411] ParamArg(slot=4, dtype=dtypes.f32)
417 Ops.INDEX dtypes.f32 [416, 414]
418 Ops.ADD dtypes.f32 [116, 417]
419 Ops.STORE dtypes.void [415, 418]
420 Ops.END dtypes.void [419, 414]
421 Ops.SINK dtypes.void [420] KernelInfo()
422 Ops.EXTERN dtypes.f32 [411] ParamArg(slot=54, dtype=dtypes.f32, device="CPU")
423 Ops.CALL dtypes.void [421, 412, 351, 22, 23, 422] CallInfo()
424 Ops.AFTER dtypes.f32 [412, 423]
425 Ops.CONST dtypes.weakint [] 28
426 Ops.EXTERN dtypes.f32 [425] ParamArg(slot=55, dtype=dtypes.f32, device="CPU")
427 Ops.PARAM dtypes.f32 [425] ParamArg(slot=0, dtype=dtypes.f32)
428 Ops.RANGE dtypes.weakint [425] (AxisType.WEAK, 0)
429 Ops.INDEX dtypes.f32 [427, 428]
430 Ops.PARAM dtypes.f32 [425] ParamArg(slot=4, dtype=dtypes.f32)
431 Ops.INDEX dtypes.f32 [430, 428]
432 Ops.ADD dtypes.f32 [132, 431]
433 Ops.STORE dtypes.void [429, 432]
434 Ops.END dtypes.void [433, 428]
435 Ops.SINK dtypes.void [434] KernelInfo()
436 Ops.EXTERN dtypes.f32 [425] ParamArg(slot=56, dtype=dtypes.f32, device="CPU")
437 Ops.CALL dtypes.void [435, 426, 351, 22, 23, 436] CallInfo()
438 Ops.AFTER dtypes.f32 [426, 437]
439 Ops.CONST dtypes.weakint [] 29
440 Ops.EXTERN dtypes.f32 [439] ParamArg(slot=57, dtype=dtypes.f32, device="CPU")
441 Ops.PARAM dtypes.f32 [439] ParamArg(slot=0, dtype=dtypes.f32)
442 Ops.RANGE dtypes.weakint [439] (AxisType.WEAK, 0)
443 Ops.INDEX dtypes.f32 [441, 442]
444 Ops.PARAM dtypes.f32 [439] ParamArg(slot=4, dtype=dtypes.f32)
445 Ops.INDEX dtypes.f32 [444, 442]
446 Ops.ADD dtypes.f32 [148, 445]
447 Ops.STORE dtypes.void [443, 446]
448 Ops.END dtypes.void [447, 442]
449 Ops.SINK dtypes.void [448] KernelInfo()
450 Ops.EXTERN dtypes.f32 [439] ParamArg(slot=58, dtype=dtypes.f32, device="CPU")
451 Ops.CALL dtypes.void [449, 440, 351, 22, 23, 450] CallInfo()
452 Ops.AFTER dtypes.f32 [440, 451]
453 Ops.CONST dtypes.weakint [] 30
454 Ops.EXTERN dtypes.f32 [453] ParamArg(slot=59, dtype=dtypes.f32, device="CPU")
455 Ops.PARAM dtypes.f32 [453] ParamArg(slot=0, dtype=dtypes.f32)
456 Ops.RANGE dtypes.weakint [453] (AxisType.WEAK, 0)
457 Ops.INDEX dtypes.f32 [455, 456]
458 Ops.PARAM dtypes.f32 [453] ParamArg(slot=4, dtype=dtypes.f32)
459 Ops.INDEX dtypes.f32 [458, 456]
460 Ops.ADD dtypes.f32 [164, 459]
461 Ops.STORE dtypes.void [457, 460]
462 Ops.END dtypes.void [461, 456]
463 Ops.SINK dtypes.void [462] KernelInfo()
464 Ops.EXTERN dtypes.f32 [453] ParamArg(slot=60, dtype=dtypes.f32, device="CPU")
465 Ops.CALL dtypes.void [463, 454, 351, 22, 23, 464] CallInfo()
466 Ops.AFTER dtypes.f32 [454, 465]
467 Ops.CONST dtypes.weakint [] 31
468 Ops.EXTERN dtypes.f32 [467] ParamArg(slot=61, dtype=dtypes.f32, device="CPU")
469 Ops.PARAM dtypes.f32 [467] ParamArg(slot=0, dtype=dtypes.f32)
470 Ops.RANGE dtypes.weakint [467] (AxisType.WEAK, 0)
471 Ops.INDEX dtypes.f32 [469, 470]
472 Ops.PARAM dtypes.f32 [467] ParamArg(slot=4, dtype=dtypes.f32)
473 Ops.INDEX dtypes.f32 [472, 470]
474 Ops.ADD dtypes.f32 [180, 473]
475 Ops.STORE dtypes.void [471, 474]
476 Ops.END dtypes.void [475, 470]
477 Ops.SINK dtypes.void [476] KernelInfo()
478 Ops.EXTERN dtypes.f32 [467] ParamArg(slot=62, dtype=dtypes.f32, device="CPU")
479 Ops.CALL dtypes.void [477, 468, 351, 22, 23, 478] CallInfo()
480 Ops.AFTER dtypes.f32 [468, 479]
481 Ops.CONST dtypes.weakint [] 32
482 Ops.EXTERN dtypes.f32 [481] ParamArg(slot=63, dtype=dtypes.f32, device="CPU")
483 Ops.PARAM dtypes.f32 [481] ParamArg(slot=0, dtype=dtypes.f32)
484 Ops.RANGE dtypes.weakint [481] (AxisType.WEAK, 0)
485 Ops.INDEX dtypes.f32 [483, 484]
486 Ops.PARAM dtypes.f32 [481] ParamArg(slot=4, dtype=dtypes.f32)
487 Ops.INDEX dtypes.f32 [486, 484]
488 Ops.ADD dtypes.f32 [196, 487]
489 Ops.STORE dtypes.void [485, 488]
490 Ops.END dtypes.void [489, 484]
491 Ops.SINK dtypes.void [490] KernelInfo()
492 Ops.EXTERN dtypes.f32 [481] ParamArg(slot=64, dtype=dtypes.f32, device="CPU")
493 Ops.CALL dtypes.void [491, 482, 351, 22, 23, 492] CallInfo()
494 Ops.AFTER dtypes.f32 [482, 493]
495 Ops.CONST dtypes.weakint [] 33
496 Ops.EXTERN dtypes.f32 [495] ParamArg(slot=65, dtype=dtypes.f32, device="CPU")
497 Ops.PARAM dtypes.f32 [495] ParamArg(slot=0, dtype=dtypes.f32)
498 Ops.RANGE dtypes.weakint [495] (AxisType.WEAK, 0)
499 Ops.INDEX dtypes.f32 [497, 498]
500 Ops.PARAM dtypes.f32 [495] ParamArg(slot=4, dtype=dtypes.f32)
501 Ops.INDEX dtypes.f32 [500, 498]
502 Ops.ADD dtypes.f32 [212, 501]
503 Ops.STORE dtypes.void [499, 502]
504 Ops.END dtypes.void [503, 498]
505 Ops.SINK dtypes.void [504] KernelInfo()
506 Ops.EXTERN dtypes.f32 [495] ParamArg(slot=66, dtype=dtypes.f32, device="CPU")
507 Ops.CALL dtypes.void [505, 496, 351, 22, 23, 506] CallInfo()
508 Ops.AFTER dtypes.f32 [496, 507]
509 Ops.CONST dtypes.weakint [] 34
510 Ops.EXTERN dtypes.f32 [509] ParamArg(slot=67, dtype=dtypes.f32, device="CPU")
511 Ops.PARAM dtypes.f32 [509] ParamArg(slot=0, dtype=dtypes.f32)
512 Ops.RANGE dtypes.weakint [509] (AxisType.WEAK, 0)
513 Ops.INDEX dtypes.f32 [511, 512]
514 Ops.PARAM dtypes.f32 [509] ParamArg(slot=4, dtype=dtypes.f32)
515 Ops.INDEX dtypes.f32 [514, 512]
516 Ops.ADD dtypes.f32 [228, 515]
517 Ops.STORE dtypes.void [513, 516]
518 Ops.END dtypes.void [517, 512]
519 Ops.SINK dtypes.void [518] KernelInfo()
520 Ops.EXTERN dtypes.f32 [509] ParamArg(slot=68, dtype=dtypes.f32, device="CPU")
521 Ops.CALL dtypes.void [519, 510, 351, 22, 23, 520] CallInfo()
522 Ops.AFTER dtypes.f32 [510, 521]
523 Ops.CONST dtypes.weakint [] 35
524 Ops.EXTERN dtypes.f32 [523] ParamArg(slot=69, dtype=dtypes.f32, device="CPU")
525 Ops.PARAM dtypes.f32 [523] ParamArg(slot=0, dtype=dtypes.f32)
526 Ops.RANGE dtypes.weakint [523] (AxisType.WEAK, 0)
527 Ops.INDEX dtypes.f32 [525, 526]
528 Ops.PARAM dtypes.f32 [523] ParamArg(slot=4, dtype=dtypes.f32)
529 Ops.INDEX dtypes.f32 [528, 526]
530 Ops.ADD dtypes.f32 [244, 529]
531 Ops.STORE dtypes.void [527, 530]
532 Ops.END dtypes.void [531, 526]
533 Ops.SINK dtypes.void [532] KernelInfo()
534 Ops.EXTERN dtypes.f32 [523] ParamArg(slot=70, dtype=dtypes.f32, device="CPU")
535 Ops.CALL dtypes.void [533, 524, 351, 22, 23, 534] CallInfo()
536 Ops.AFTER dtypes.f32 [524, 535]
537 Ops.CONST dtypes.weakint [] 36
538 Ops.EXTERN dtypes.f32 [537] ParamArg(slot=71, dtype=dtypes.f32, device="CPU")
539 Ops.PARAM dtypes.f32 [537] ParamArg(slot=0, dtype=dtypes.f32)
540 Ops.RANGE dtypes.weakint [537] (AxisType.WEAK, 0)
541 Ops.INDEX dtypes.f32 [539, 540]
542 Ops.PARAM dtypes.f32 [537] ParamArg(slot=4, dtype=dtypes.f32)
543 Ops.INDEX dtypes.f32 [542, 540]
544 Ops.ADD dtypes.f32 [260, 543]
545 Ops.STORE dtypes.void [541, 544]
546 Ops.END dtypes.void [545, 540]
547 Ops.SINK dtypes.void [546] KernelInfo()
548 Ops.EXTERN dtypes.f32 [537] ParamArg(slot=72, dtype=dtypes.f32, device="CPU")
549 Ops.CALL dtypes.void [547, 538, 351, 22, 23, 548] CallInfo()
550 Ops.AFTER dtypes.f32 [538, 549]
551 Ops.CONST dtypes.weakint [] 37
552 Ops.EXTERN dtypes.f32 [551] ParamArg(slot=73, dtype=dtypes.f32, device="CPU")
553 Ops.PARAM dtypes.f32 [551] ParamArg(slot=0, dtype=dtypes.f32)
554 Ops.RANGE dtypes.weakint [551] (AxisType.WEAK, 0)
555 Ops.INDEX dtypes.f32 [553, 554]
556 Ops.PARAM dtypes.f32 [551] ParamArg(slot=4, dtype=dtypes.f32)
557 Ops.INDEX dtypes.f32 [556, 554]
558 Ops.ADD dtypes.f32 [276, 557]
559 Ops.STORE dtypes.void [555, 558]
560 Ops.END dtypes.void [559, 554]
561 Ops.SINK dtypes.void [560] KernelInfo()
562 Ops.EXTERN dtypes.f32 [551] ParamArg(slot=74, dtype=dtypes.f32, device="CPU")
563 Ops.CALL dtypes.void [561, 552, 351, 22, 23, 562] CallInfo()
564 Ops.AFTER dtypes.f32 [552, 563]
565 Ops.CONST dtypes.weakint [] 38
566 Ops.EXTERN dtypes.f32 [565] ParamArg(slot=75, dtype=dtypes.f32, device="CPU")
567 Ops.PARAM dtypes.f32 [565] ParamArg(slot=0, dtype=dtypes.f32)
568 Ops.RANGE dtypes.weakint [565] (AxisType.WEAK, 0)
569 Ops.INDEX dtypes.f32 [567, 568]
570 Ops.PARAM dtypes.f32 [565] ParamArg(slot=4, dtype=dtypes.f32)
571 Ops.INDEX dtypes.f32 [570, 568]
572 Ops.ADD dtypes.f32 [292, 571]
573 Ops.STORE dtypes.void [569, 572]
574 Ops.END dtypes.void [573, 568]
575 Ops.SINK dtypes.void [574] KernelInfo()
576 Ops.EXTERN dtypes.f32 [565] ParamArg(slot=76, dtype=dtypes.f32, device="CPU")
577 Ops.CALL dtypes.void [575, 566, 351, 22, 23, 576] CallInfo()
578 Ops.AFTER dtypes.f32 [566, 577]
579 Ops.CONST dtypes.weakint [] 39
580 Ops.EXTERN dtypes.f32 [579] ParamArg(slot=77, dtype=dtypes.f32, device="CPU")
581 Ops.PARAM dtypes.f32 [579] ParamArg(slot=0, dtype=dtypes.f32)
582 Ops.RANGE dtypes.weakint [579] (AxisType.WEAK, 0)
583 Ops.INDEX dtypes.f32 [581, 582]
584 Ops.PARAM dtypes.f32 [579] ParamArg(slot=4, dtype=dtypes.f32)
585 Ops.INDEX dtypes.f32 [584, 582]
586 Ops.ADD dtypes.f32 [308, 585]
587 Ops.STORE dtypes.void [583, 586]
588 Ops.END dtypes.void [587, 582]
589 Ops.SINK dtypes.void [588] KernelInfo()
590 Ops.EXTERN dtypes.f32 [579] ParamArg(slot=78, dtype=dtypes.f32, device="CPU")
591 Ops.CALL dtypes.void [589, 580, 351, 22, 23, 590] CallInfo()
592 Ops.AFTER dtypes.f32 [580, 591]
593 Ops.CONST dtypes.weakint [] 40
594 Ops.EXTERN dtypes.f32 [593] ParamArg(slot=79, dtype=dtypes.f32, device="CPU")
595 Ops.PARAM dtypes.f32 [593] ParamArg(slot=0, dtype=dtypes.f32)
596 Ops.RANGE dtypes.weakint [593] (AxisType.WEAK, 0)
597 Ops.INDEX dtypes.f32 [595, 596]
598 Ops.PARAM dtypes.f32 [593] ParamArg(slot=4, dtype=dtypes.f32)
599 Ops.INDEX dtypes.f32 [598, 596]
600 Ops.ADD dtypes.f32 [324, 599]
601 Ops.STORE dtypes.void [597, 600]
602 Ops.END dtypes.void [601, 596]
603 Ops.SINK dtypes.void [602] KernelInfo()
604 Ops.EXTERN dtypes.f32 [593] ParamArg(slot=80, dtype=dtypes.f32, device="CPU")
605 Ops.CALL dtypes.void [603, 594, 351, 22, 23, 604] CallInfo()
606 Ops.AFTER dtypes.f32 [594, 605]
607 Ops.CONST dtypes.weakint [] 41
608 Ops.EXTERN dtypes.f32 [607] ParamArg(slot=81, dtype=dtypes.f32, device="CPU")
609 Ops.PARAM dtypes.f32 [607] ParamArg(slot=0, dtype=dtypes.f32)
610 Ops.RANGE dtypes.weakint [607] (AxisType.WEAK, 0)
611 Ops.INDEX dtypes.f32 [609, 610]
612 Ops.PARAM dtypes.f32 [607] ParamArg(slot=4, dtype=dtypes.f32)
613 Ops.INDEX dtypes.f32 [612, 610]
614 Ops.ADD dtypes.f32 [347, 613]
615 Ops.STORE dtypes.void [611, 614]
616 Ops.END dtypes.void [615, 610]
617 Ops.SINK dtypes.void [616] KernelInfo()
618 Ops.EXTERN dtypes.f32 [607] ParamArg(slot=82, dtype=dtypes.f32, device="CPU")
619 Ops.CALL dtypes.void [617, 608, 351, 22, 23, 618] CallInfo()
620 Ops.AFTER dtypes.f32 [608, 619]
621 Ops.SINK dtypes.void [26, 49, 63, 77, 93, 109, 125, 141, 157, 173, 189, 205, 221, 237, 253, 269, 285, 301, 317, 333, 354, 368, 382, 396, 410, 424, 438, 452, 466, 480, 494, 508, 522, 536, 550, 564, 578, 592, 606, 620]

