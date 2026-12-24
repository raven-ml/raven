# tolk D80 D126 D141 D151 D342 golden=d20eb792dbb3b831637d6bf832dbfb39
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 256
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 8), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 8), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 5
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 2
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.AFTER dtypes.i32 [12, 6]
14 Ops.RANGE dtypes.i32 [13] (AxisType.WEAK, 1)
15 Ops.CONST dtypes.weakint [] 4
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.SHL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [10, 17]
19 Ops.SHRINK dtypes.f32 [2, 18, 16]
20 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
21 Ops.SHRINK dtypes.f32 [20, 18, 16]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.CONST dtypes.weakint [] 0
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.f32 [22, 24]
26 Ops.CONST dtypes.weakint [] 1
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.INDEX dtypes.f32 [22, 27]
29 Ops.INDEX dtypes.f32 [22, 12]
30 Ops.CONST dtypes.weakint [] 3
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.INDEX dtypes.f32 [22, 31]
33 Ops.ADD dtypes.i32 [18, 16]
34 Ops.SHRINK dtypes.f32 [20, 33, 16]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.INDEX dtypes.f32 [35, 24]
37 Ops.INDEX dtypes.f32 [35, 27]
38 Ops.INDEX dtypes.f32 [35, 12]
39 Ops.INDEX dtypes.f32 [35, 31]
40 Ops.CONST dtypes.weakint [] 8
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.ADD dtypes.i32 [18, 41]
43 Ops.SHRINK dtypes.f32 [20, 42, 16]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.INDEX dtypes.f32 [44, 24]
46 Ops.INDEX dtypes.f32 [44, 27]
47 Ops.INDEX dtypes.f32 [44, 12]
48 Ops.INDEX dtypes.f32 [44, 31]
49 Ops.CONST dtypes.weakint [] 12
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.ADD dtypes.i32 [18, 50]
52 Ops.SHRINK dtypes.f32 [20, 51, 16]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.INDEX dtypes.f32 [53, 24]
55 Ops.INDEX dtypes.f32 [53, 27]
56 Ops.INDEX dtypes.f32 [53, 12]
57 Ops.INDEX dtypes.f32 [53, 31]
58 Ops.STACK dtypes.f32 [25, 28, 29, 32, 36, 37, 38, 39, 45, 46, 47, 48, 54, 55, 56, 57]
59 Ops.PARAM dtypes.f32 [40] ParamArg(slot=2, dtype=dtypes.f32)
60 Ops.INDEX dtypes.f32 [59, 7]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.STACK dtypes.f32 [61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61]
63 Ops.ADD dtypes.f32 [58, 62]
64 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
65 Ops.CAST dtypes.f32 [64] dtypes.f32
66 Ops.MUL dtypes.f32 [63, 65]
67 Ops.CMPNE dtypes.bool [66, 66]
68 Ops.CONST dtypes.weakfloat [] nan
69 Ops.CAST dtypes.f32 [68] dtypes.f32
70 Ops.CONST dtypes.weakfloat [] -150.0
71 Ops.CAST dtypes.f32 [70] dtypes.f32
72 Ops.CMPLT dtypes.bool [66, 71]
73 Ops.CONST dtypes.weakfloat [] 0.0
74 Ops.CAST dtypes.f32 [73] dtypes.f32
75 Ops.CONST dtypes.weakfloat [] 128.0
76 Ops.CAST dtypes.f32 [75] dtypes.f32
77 Ops.CMPLT dtypes.bool [66, 76]
78 Ops.CONST dtypes.bool [] False
79 Ops.CAST dtypes.bool [78] dtypes.bool
80 Ops.CMPEQ dtypes.bool [77, 79]
81 Ops.CONST dtypes.weakfloat [] inf
82 Ops.CAST dtypes.f32 [81] dtypes.f32
83 Ops.CONST dtypes.weakfloat [] 0.00015359208919107914
84 Ops.CAST dtypes.f32 [83] dtypes.f32
85 Ops.CMPNE dtypes.bool [66, 82]
86 Ops.CONST dtypes.weakfloat [] -inf
87 Ops.CAST dtypes.f32 [86] dtypes.f32
88 Ops.CMPNE dtypes.bool [66, 87]
89 Ops.WHERE dtypes.f32 [88, 66, 74]
90 Ops.WHERE dtypes.f32 [67, 74, 89]
91 Ops.WHERE dtypes.f32 [85, 90, 74]
92 Ops.CMPLT dtypes.bool [91, 74]
93 Ops.CONST dtypes.weakfloat [] -0.5
94 Ops.CAST dtypes.f32 [93] dtypes.f32
95 Ops.CONST dtypes.weakfloat [] 0.5
96 Ops.CAST dtypes.f32 [95] dtypes.f32
97 Ops.WHERE dtypes.f32 [92, 94, 96]
98 Ops.ADD dtypes.f32 [91, 97]
99 Ops.CAST dtypes.i32 [98] dtypes.i32
100 Ops.CAST dtypes.f32 [99] dtypes.f32
101 Ops.SUB dtypes.f32 [91, 100]
102 Ops.CONST dtypes.weakfloat [] 0.0013392627006396651
103 Ops.CAST dtypes.f32 [102] dtypes.f32
104 Ops.MULACC dtypes.f32 [84, 101, 103]
105 Ops.CONST dtypes.weakfloat [] 0.009618384763598442
106 Ops.CAST dtypes.f32 [105] dtypes.f32
107 Ops.MULACC dtypes.f32 [104, 101, 106]
108 Ops.CONST dtypes.weakfloat [] 0.055503472685813904
109 Ops.CAST dtypes.f32 [108] dtypes.f32
110 Ops.MULACC dtypes.f32 [107, 101, 109]
111 Ops.CONST dtypes.weakfloat [] 0.24022644758224487
112 Ops.CAST dtypes.f32 [111] dtypes.f32
113 Ops.MULACC dtypes.f32 [110, 101, 112]
114 Ops.CONST dtypes.weakfloat [] 0.6931471824645996
115 Ops.CAST dtypes.f32 [114] dtypes.f32
116 Ops.MULACC dtypes.f32 [113, 101, 115]
117 Ops.CONST dtypes.weakfloat [] 1.0
118 Ops.CAST dtypes.f32 [117] dtypes.f32
119 Ops.MULACC dtypes.f32 [116, 101, 118]
120 Ops.SHR dtypes.i32 [99, 27]
121 Ops.CONST dtypes.weakint [] 127
122 Ops.CAST dtypes.i32 [121] dtypes.i32
123 Ops.ADD dtypes.i32 [120, 122]
124 Ops.CAST dtypes.u32 [123] dtypes.u32
125 Ops.CONST dtypes.weakint [] 23
126 Ops.CAST dtypes.u32 [125] dtypes.u32
127 Ops.SHL dtypes.u32 [124, 126]
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.BITCAST dtypes.f32 [128] dtypes.f32
130 Ops.MUL dtypes.f32 [119, 129]
131 Ops.CAST dtypes.u32 [99] dtypes.u32
132 Ops.CAST dtypes.u32 [120] dtypes.u32
133 Ops.SUB dtypes.u32 [131, 132]
134 Ops.CAST dtypes.i32 [133] dtypes.i32
135 Ops.CAST dtypes.u32 [134] dtypes.u32
136 Ops.CAST dtypes.u32 [121] dtypes.u32
137 Ops.ADD dtypes.u32 [135, 136]
138 Ops.CAST dtypes.i32 [137] dtypes.i32
139 Ops.CAST dtypes.u32 [138] dtypes.u32
140 Ops.SHL dtypes.u32 [139, 126]
141 Ops.CAST dtypes.i32 [140] dtypes.i32
142 Ops.BITCAST dtypes.f32 [141] dtypes.f32
143 Ops.MUL dtypes.f32 [130, 142]
144 Ops.WHERE dtypes.f32 [80, 82, 143]
145 Ops.WHERE dtypes.f32 [72, 74, 144]
146 Ops.WHERE dtypes.f32 [67, 69, 145]
147 Ops.PARAM dtypes.f32 [40] ParamArg(slot=3, dtype=dtypes.f32)
148 Ops.INDEX dtypes.f32 [147, 7]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.STACK dtypes.f32 [149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149]
151 Ops.MUL dtypes.f32 [146, 150]
152 Ops.INDEX dtypes.f32 [151, 24]
153 Ops.INDEX dtypes.f32 [151, 27]
154 Ops.INDEX dtypes.f32 [151, 12]
155 Ops.INDEX dtypes.f32 [151, 31]
156 Ops.STACK dtypes.f32 [152, 153, 154, 155]
157 Ops.STORE dtypes.void [19, 156]
158 Ops.SHRINK dtypes.f32 [2, 33, 16]
159 Ops.INDEX dtypes.f32 [151, 16]
160 Ops.INDEX dtypes.f32 [151, 9]
161 Ops.CONST dtypes.weakint [] 6
162 Ops.CAST dtypes.i32 [161] dtypes.i32
163 Ops.INDEX dtypes.f32 [151, 162]
164 Ops.CONST dtypes.weakint [] 7
165 Ops.CAST dtypes.i32 [164] dtypes.i32
166 Ops.INDEX dtypes.f32 [151, 165]
167 Ops.STACK dtypes.f32 [159, 160, 163, 166]
168 Ops.STORE dtypes.void [158, 167]
169 Ops.SHRINK dtypes.f32 [2, 42, 16]
170 Ops.INDEX dtypes.f32 [151, 41]
171 Ops.CONST dtypes.weakint [] 9
172 Ops.CAST dtypes.i32 [171] dtypes.i32
173 Ops.INDEX dtypes.f32 [151, 172]
174 Ops.CONST dtypes.weakint [] 10
175 Ops.CAST dtypes.i32 [174] dtypes.i32
176 Ops.INDEX dtypes.f32 [151, 175]
177 Ops.CONST dtypes.weakint [] 11
178 Ops.CAST dtypes.i32 [177] dtypes.i32
179 Ops.INDEX dtypes.f32 [151, 178]
180 Ops.STACK dtypes.f32 [170, 173, 176, 179]
181 Ops.STORE dtypes.void [169, 180]
182 Ops.SHRINK dtypes.f32 [2, 51, 16]
183 Ops.INDEX dtypes.f32 [151, 50]
184 Ops.CONST dtypes.weakint [] 13
185 Ops.CAST dtypes.i32 [184] dtypes.i32
186 Ops.INDEX dtypes.f32 [151, 185]
187 Ops.CONST dtypes.weakint [] 14
188 Ops.CAST dtypes.i32 [187] dtypes.i32
189 Ops.INDEX dtypes.f32 [151, 188]
190 Ops.CONST dtypes.weakint [] 15
191 Ops.CAST dtypes.i32 [190] dtypes.i32
192 Ops.INDEX dtypes.f32 [151, 191]
193 Ops.STACK dtypes.f32 [183, 186, 189, 192]
194 Ops.STORE dtypes.void [182, 193]
195 Ops.AFTER dtypes.void [0, 157, 168, 181, 194]
196 Ops.END dtypes.void [195, 14]
197 Ops.END dtypes.void [196, 6]
198 Ops.SINK dtypes.void [197] KernelInfo(name="E_8_2_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.UPCAST)),), optimized=True, split=(8, 4, 5))
199 Ops.CONST dtypes.weakint [] 48
200 Ops.PARAM dtypes.u8 [199] ParamArg(slot=0, dtype=dtypes.u8, name="args")
201 Ops.BITCAST dtypes.u64 [200] dtypes.u64
202 Ops.INDEX dtypes.u64 [201, 24]
203 Ops.LOAD dtypes.u64 [202]
204 Ops.REFPARAM dtypes.f32 [1, 203] ParamArg(slot=0, dtype=dtypes.f32)
205 Ops.BITCAST dtypes.i32 [200] dtypes.i32
206 Ops.INDEX dtypes.i32 [205, 41]
207 Ops.LOAD dtypes.i32 [206]
208 Ops.INDEX dtypes.i32 [205, 172]
209 Ops.LOAD dtypes.i32 [208]
210 Ops.SUB dtypes.i32 [209, 207]
211 Ops.RANGE dtypes.i32 [210] (AxisType.WEAK, 0)
212 Ops.ADD dtypes.i32 [207, 211]
213 Ops.SHL dtypes.i32 [212, 9]
214 Ops.AFTER dtypes.i32 [12, 211]
215 Ops.RANGE dtypes.i32 [214] (AxisType.WEAK, 1)
216 Ops.SHL dtypes.i32 [215, 16]
217 Ops.ADD dtypes.i32 [213, 216]
218 Ops.SHRINK dtypes.f32 [204, 217, 16]
219 Ops.INDEX dtypes.u64 [201, 27]
220 Ops.LOAD dtypes.u64 [219]
221 Ops.REFPARAM dtypes.f32 [1, 220] ParamArg(slot=1, dtype=dtypes.f32)
222 Ops.SHRINK dtypes.f32 [221, 217, 16]
223 Ops.LOAD dtypes.f32 [222]
224 Ops.INDEX dtypes.f32 [223, 24]
225 Ops.INDEX dtypes.f32 [223, 27]
226 Ops.INDEX dtypes.f32 [223, 12]
227 Ops.INDEX dtypes.f32 [223, 31]
228 Ops.ADD dtypes.i32 [217, 16]
229 Ops.SHRINK dtypes.f32 [221, 228, 16]
230 Ops.LOAD dtypes.f32 [229]
231 Ops.INDEX dtypes.f32 [230, 24]
232 Ops.INDEX dtypes.f32 [230, 27]
233 Ops.INDEX dtypes.f32 [230, 12]
234 Ops.INDEX dtypes.f32 [230, 31]
235 Ops.ADD dtypes.i32 [217, 41]
236 Ops.SHRINK dtypes.f32 [221, 235, 16]
237 Ops.LOAD dtypes.f32 [236]
238 Ops.INDEX dtypes.f32 [237, 24]
239 Ops.INDEX dtypes.f32 [237, 27]
240 Ops.INDEX dtypes.f32 [237, 12]
241 Ops.INDEX dtypes.f32 [237, 31]
242 Ops.ADD dtypes.i32 [217, 50]
243 Ops.SHRINK dtypes.f32 [221, 242, 16]
244 Ops.LOAD dtypes.f32 [243]
245 Ops.INDEX dtypes.f32 [244, 24]
246 Ops.INDEX dtypes.f32 [244, 27]
247 Ops.INDEX dtypes.f32 [244, 12]
248 Ops.INDEX dtypes.f32 [244, 31]
249 Ops.STACK dtypes.f32 [224, 225, 226, 227, 231, 232, 233, 234, 238, 239, 240, 241, 245, 246, 247, 248]
250 Ops.INDEX dtypes.u64 [201, 12]
251 Ops.LOAD dtypes.u64 [250]
252 Ops.REFPARAM dtypes.f32 [40, 251] ParamArg(slot=2, dtype=dtypes.f32)
253 Ops.INDEX dtypes.f32 [252, 212]
254 Ops.LOAD dtypes.f32 [253]
255 Ops.STACK dtypes.f32 [254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254]
256 Ops.ADD dtypes.f32 [249, 255]
257 Ops.MUL dtypes.f32 [256, 65]
258 Ops.CMPNE dtypes.bool [257, 257]
259 Ops.CMPLT dtypes.bool [257, 71]
260 Ops.CMPLT dtypes.bool [257, 76]
261 Ops.CMPEQ dtypes.bool [260, 79]
262 Ops.CMPNE dtypes.bool [257, 82]
263 Ops.CMPNE dtypes.bool [257, 87]
264 Ops.WHERE dtypes.f32 [263, 257, 74]
265 Ops.WHERE dtypes.f32 [258, 74, 264]
266 Ops.WHERE dtypes.f32 [262, 265, 74]
267 Ops.CMPLT dtypes.bool [266, 74]
268 Ops.WHERE dtypes.f32 [267, 94, 96]
269 Ops.ADD dtypes.f32 [266, 268]
270 Ops.CAST dtypes.i32 [269] dtypes.i32
271 Ops.CAST dtypes.f32 [270] dtypes.f32
272 Ops.SUB dtypes.f32 [266, 271]
273 Ops.MULACC dtypes.f32 [84, 272, 103]
274 Ops.MULACC dtypes.f32 [273, 272, 106]
275 Ops.MULACC dtypes.f32 [274, 272, 109]
276 Ops.MULACC dtypes.f32 [275, 272, 112]
277 Ops.MULACC dtypes.f32 [276, 272, 115]
278 Ops.MULACC dtypes.f32 [277, 272, 118]
279 Ops.SHR dtypes.i32 [270, 27]
280 Ops.ADD dtypes.i32 [279, 122]
281 Ops.CAST dtypes.u32 [280] dtypes.u32
282 Ops.SHL dtypes.u32 [281, 126]
283 Ops.CAST dtypes.i32 [282] dtypes.i32
284 Ops.BITCAST dtypes.f32 [283] dtypes.f32
285 Ops.MUL dtypes.f32 [278, 284]
286 Ops.CAST dtypes.u32 [270] dtypes.u32
287 Ops.CAST dtypes.u32 [279] dtypes.u32
288 Ops.SUB dtypes.u32 [286, 287]
289 Ops.CAST dtypes.i32 [288] dtypes.i32
290 Ops.CAST dtypes.u32 [289] dtypes.u32
291 Ops.ADD dtypes.u32 [290, 136]
292 Ops.CAST dtypes.i32 [291] dtypes.i32
293 Ops.CAST dtypes.u32 [292] dtypes.u32
294 Ops.SHL dtypes.u32 [293, 126]
295 Ops.CAST dtypes.i32 [294] dtypes.i32
296 Ops.BITCAST dtypes.f32 [295] dtypes.f32
297 Ops.MUL dtypes.f32 [285, 296]
298 Ops.WHERE dtypes.f32 [261, 82, 297]
299 Ops.WHERE dtypes.f32 [259, 74, 298]
300 Ops.WHERE dtypes.f32 [258, 69, 299]
301 Ops.INDEX dtypes.u64 [201, 31]
302 Ops.LOAD dtypes.u64 [301]
303 Ops.REFPARAM dtypes.f32 [40, 302] ParamArg(slot=3, dtype=dtypes.f32)
304 Ops.INDEX dtypes.f32 [303, 212]
305 Ops.LOAD dtypes.f32 [304]
306 Ops.STACK dtypes.f32 [305, 305, 305, 305, 305, 305, 305, 305, 305, 305, 305, 305, 305, 305, 305, 305]
307 Ops.MUL dtypes.f32 [300, 306]
308 Ops.INDEX dtypes.f32 [307, 24]
309 Ops.INDEX dtypes.f32 [307, 27]
310 Ops.INDEX dtypes.f32 [307, 12]
311 Ops.INDEX dtypes.f32 [307, 31]
312 Ops.STACK dtypes.f32 [308, 309, 310, 311]
313 Ops.STORE dtypes.void [218, 312]
314 Ops.SHRINK dtypes.f32 [204, 228, 16]
315 Ops.INDEX dtypes.f32 [307, 16]
316 Ops.INDEX dtypes.f32 [307, 9]
317 Ops.INDEX dtypes.f32 [307, 162]
318 Ops.INDEX dtypes.f32 [307, 165]
319 Ops.STACK dtypes.f32 [315, 316, 317, 318]
320 Ops.STORE dtypes.void [314, 319]
321 Ops.SHRINK dtypes.f32 [204, 235, 16]
322 Ops.INDEX dtypes.f32 [307, 41]
323 Ops.INDEX dtypes.f32 [307, 172]
324 Ops.INDEX dtypes.f32 [307, 175]
325 Ops.INDEX dtypes.f32 [307, 178]
326 Ops.STACK dtypes.f32 [322, 323, 324, 325]
327 Ops.STORE dtypes.void [321, 326]
328 Ops.SHRINK dtypes.f32 [204, 242, 16]
329 Ops.INDEX dtypes.f32 [307, 50]
330 Ops.INDEX dtypes.f32 [307, 185]
331 Ops.INDEX dtypes.f32 [307, 188]
332 Ops.INDEX dtypes.f32 [307, 191]
333 Ops.STACK dtypes.f32 [329, 330, 331, 332]
334 Ops.STORE dtypes.void [328, 333]
335 Ops.AFTER dtypes.void [0, 313, 320, 327, 334]
336 Ops.END dtypes.void [335, 215]
337 Ops.END dtypes.void [336, 211]
338 Ops.SINK dtypes.void [337] KernelInfo(name="E_8_2_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=9984, lds=2112, mem=2112), optimized=True, split=(8, 4, 5))
339 Ops.LINEAR dtypes.void [199, 200, 201, 23, 24, 202, 203, 205, 40, 41, 206, 207, 171, 172, 208, 209, 26, 27, 219, 220, 11, 12, 250, 251, 30, 31, 301, 302, 0, 1, 204, 210, 8, 9, 15, 16, 221, 49, 50, 252, 64, 65, 68, 69, 70, 71, 73, 74, 75, 76, 78, 79, 81, 82, 83, 84, 86, 87, 93, 94, 95, 96, 102, 103, 105, 106, 108, 109, 111, 112, 114, 115, 117, 118, 121, 122, 125, 126, 136, 303, 161, 162, 164, 165, 174, 175, 177, 178, 184, 185, 187, 188, 190, 191, 211, 212, 253, 254, 304, 305, 213, 214, 255, 306, 215, 216, 217, 222, 223, 228, 229, 230, 235, 236, 237, 242, 243, 244, 218, 224, 225, 226, 227, 231, 232, 233, 234, 238, 239, 240, 241, 245, 246, 247, 248, 249, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 307, 308, 309, 310, 311, 312, 314, 315, 316, 317, 318, 319, 321, 322, 323, 324, 325, 326, 328, 329, 330, 331, 332, 333, 313, 320, 327, 334, 335, 336, 337, 338]
340 Ops.SOURCE dtypes.void [] "typedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float16 tolk_lanes_fma(float16 a, float16 b, float16 c) { return (float16){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7]), __builtin_fmaf(a[8], b[8], c[8]), __builtin_fmaf(a[9], b[9], c[9]), __builtin_fmaf(a[10], b[10], c[10]), __builtin_fmaf(a[11], b[11], c[11]), __builtin_fmaf(a[12], b[12], c[12]), __builtin_fmaf(a[13], b[13], c[13]), __builtin_fmaf(a[14], b[14], c[14]), __builtin_fmaf(a[15], b[15], c[15])}; }\n#endif\n__attribute__((min_vector_width(512))) void E_8_2_16(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val6 = (*(((float*)(val4))+alu0));\n    float val7 = (*(((float*)(val5))+alu0));\n    for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {\n      int alu1 = ((alu0<<5)+(Lidx1<<4));\n      float4 val8 = (*((float4*)((((float*)(val3))+alu1))));\n      int alu2 = (alu1+4);\n      float4 val9 = (*((float4*)((((float*)(val3))+alu2))));\n      int alu3 = (alu1+8);\n      float4 val10 = (*((float4*)((((float*)(val3))+alu3))));\n      int alu4 = (alu1+12);\n      float4 val11 = (*((float4*)((((float*)(val3))+alu4))));\n      float16 alu5 = (((float16){val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3],val11[0],val11[1],val11[2],val11[3]}+(float16){val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6})*1.4426950216293335f);\n      int16 alu6 = (alu5!=alu5);\n      float16 alu7 = ((alu5!=((float)(-__builtin_inff())))?alu5:0.0f);\n      float16 alu8 = (alu6?0.0f:alu7);\n      float16 alu9 = ((alu5!=((float)(__builtin_inff())))?alu8:0.0f);\n      float16 alu10 = ((alu9<0.0f)?((float16)(-0.5f)):0.5f);\n      int16 cast0 = __builtin_convertvector((alu9+alu10), int16);\n      float16 cast1 = __builtin_convertvector(cast0, float16);\n      float16 alu11 = (alu9-cast1);\n      int16 alu12 = (cast0>>1);\n      unsigned_int16 cast2 = __builtin_convertvector((alu12+127), unsigned_int16);\n      int16 cast3 = __builtin_convertvector((cast2<<23u), int16);\n      unsigned_int16 cast4 = __builtin_convertvector(cast0, unsigned_int16);\n      unsigned_int16 cast5 = __builtin_convertvector(alu12, unsigned_int16);\n      int16 cast6 = __builtin_convertvector((cast4-cast5), int16);\n      unsigned_int16 cast7 = __builtin_convertvector(cast6, unsigned_int16);\n      int16 cast8 = __builtin_convertvector((cast7+127u), int16);\n      unsigned_int16 cast9 = __builtin_convertvector(cast8, unsigned_int16);\n      int16 cast10 = __builtin_convertvector((cast9<<23u), int16);\n      float16 alu13 = ((~((alu5<128.0f)^0))?((float)(__builtin_inff())):(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(((float16)(0.00015359208919107914f)), alu11, ((float16)(0.0013392627006396651f))), alu11, ((float16)(0.009618384763598442f))), alu11, ((float16)(0.055503472685813904f))), alu11, ((float16)(0.24022644758224487f))), alu11, ((float16)(0.6931471824645996f))), alu11, ((float16)(1.0f)))*((float16)((int16)(cast3)))*((float16)((int16)(cast10)))));\n      float16 alu14 = ((alu5<-150.0f)?0.0f:alu13);\n      float16 alu15 = (alu6?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu14);\n      float16 alu16 = (alu15*(float16){val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7});\n      *((float4*)((((float*)(val0))+alu1))) = ((float4)__builtin_shufflevector(alu16, alu16, 0, 1, 2, 3));\n      *((float4*)((((float*)(val0))+alu2))) = ((float4)__builtin_shufflevector(alu16, alu16, 4, 5, 6, 7));\n      *((float4*)((((float*)(val0))+alu3))) = ((float4)__builtin_shufflevector(alu16, alu16, 8, 9, 10, 11));\n      *((float4*)((((float*)(val0))+alu4))) = ((float4)__builtin_shufflevector(alu16, alu16, 12, 13, 14, 15));\n    }\n  }\n}\n"
341 Ops.PROGRAM dtypes.void [338, 339, 340] ProgramInfo(global_size=(8, 1, 1), params=(%2, %20, %59, %147, %3, %4), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
342 Ops.SINK dtypes.void [198, 341]

