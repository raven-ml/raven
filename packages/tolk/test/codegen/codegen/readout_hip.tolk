# tolk D89 D480 D735 golden=4b57daf048806656062ce809cf412504
0 Ops.CONST dtypes.weakint [] 768
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 4
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.SPECIAL dtypes.i32 [3] "lidx0"
9 Ops.ADD dtypes.i32 [7, 8]
10 Ops.CONST dtypes.weakint [] 3
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SPECIAL dtypes.i32 [11] "gidx1"
13 Ops.CONST dtypes.weakint [] 8
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SHL dtypes.i32 [12, 14]
16 Ops.ADD dtypes.i32 [9, 15]
17 Ops.INDEX dtypes.f32 [1, 16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
20 Ops.AFTER dtypes.f32 [19, 12, 4, 8]
21 Ops.CONST dtypes.weakint [] 0
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.f32 [20, 22]
24 Ops.CONST dtypes.weakfloat [] 0.0
25 Ops.CAST dtypes.f32 [24] dtypes.f32
26 Ops.STORE dtypes.void [23, 25]
27 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
28 Ops.SPECIAL dtypes.i32 [3] "lidx1"
29 Ops.AFTER dtypes.f32 [27, 28, 12, 4, 8]
30 Ops.INDEX dtypes.f32 [29, 22]
31 Ops.STORE dtypes.void [30, 25]
32 Ops.RANGE dtypes.i32 [3] (AxisType.WEAK, 0)
33 Ops.AFTER dtypes.f32 [27, 31, 32]
34 Ops.INDEX dtypes.f32 [33, 22]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
37 Ops.AFTER dtypes.f32 [36, 28, 32, 12, 4, 8]
38 Ops.INDEX dtypes.f32 [37, 22]
39 Ops.STORE dtypes.void [38, 25]
40 Ops.AFTER dtypes.i32 [6, 32]
41 Ops.RANGE dtypes.i32 [40] (AxisType.WEAK, 0, 256)
42 Ops.AFTER dtypes.i32 [6, 41]
43 Ops.RANGE dtypes.i32 [42] (AxisType.WEAK, 1)
44 Ops.AFTER dtypes.f32 [36, 39, 43, 41]
45 Ops.INDEX dtypes.f32 [44, 22]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.CONST dtypes.weakint [] 196608
48 Ops.PARAM dtypes.f32 [47] ParamArg(slot=1, dtype=dtypes.f32)
49 Ops.CONST dtypes.weakint [] 192
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.MUL dtypes.i32 [32, 50]
52 Ops.CONST dtypes.weakint [] 48
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.MUL dtypes.i32 [41, 53]
55 Ops.ADD dtypes.i32 [51, 54]
56 Ops.MUL dtypes.i32 [28, 11]
57 Ops.ADD dtypes.i32 [55, 56]
58 Ops.ADD dtypes.i32 [57, 12]
59 Ops.CONST dtypes.weakint [] 49152
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.MUL dtypes.i32 [43, 60]
62 Ops.ADD dtypes.i32 [58, 61]
63 Ops.INDEX dtypes.f32 [48, 62]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.CONST dtypes.weakint [] 16777216
66 Ops.PARAM dtypes.f32 [65] ParamArg(slot=2, dtype=dtypes.f32)
67 Ops.CONST dtypes.weakint [] 12
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.SHL dtypes.i32 [43, 68]
70 Ops.ADD dtypes.i32 [9, 69]
71 Ops.CONST dtypes.weakint [] 20
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.SHL dtypes.i32 [32, 72]
74 Ops.CONST dtypes.weakint [] 18
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.SHL dtypes.i32 [41, 75]
77 Ops.ADD dtypes.i32 [73, 76]
78 Ops.CONST dtypes.weakint [] 14
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.SHL dtypes.i32 [28, 79]
81 Ops.ADD dtypes.i32 [77, 80]
82 Ops.ADD dtypes.i32 [70, 81]
83 Ops.INDEX dtypes.f32 [66, 82]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.ADD dtypes.f32 [64, 84]
86 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
87 Ops.CAST dtypes.f32 [86] dtypes.f32
88 Ops.MUL dtypes.f32 [85, 87]
89 Ops.EXP2 dtypes.f32 [88]
90 Ops.CONST dtypes.weakint [] 3072
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.ADD dtypes.i32 [62, 91]
93 Ops.INDEX dtypes.f32 [48, 92]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.CONST dtypes.weakint [] 256
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.ADD dtypes.i32 [82, 96]
98 Ops.INDEX dtypes.f32 [66, 97]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.ADD dtypes.f32 [94, 99]
101 Ops.MUL dtypes.f32 [100, 87]
102 Ops.EXP2 dtypes.f32 [101]
103 Ops.ADD dtypes.f32 [89, 102]
104 Ops.CONST dtypes.weakint [] 6144
105 Ops.CAST dtypes.i32 [104] dtypes.i32
106 Ops.ADD dtypes.i32 [62, 105]
107 Ops.INDEX dtypes.f32 [48, 106]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.CONST dtypes.weakint [] 512
110 Ops.CAST dtypes.i32 [109] dtypes.i32
111 Ops.ADD dtypes.i32 [82, 110]
112 Ops.INDEX dtypes.f32 [66, 111]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.ADD dtypes.f32 [108, 113]
115 Ops.MUL dtypes.f32 [114, 87]
116 Ops.EXP2 dtypes.f32 [115]
117 Ops.ADD dtypes.f32 [103, 116]
118 Ops.CONST dtypes.weakint [] 9216
119 Ops.CAST dtypes.i32 [118] dtypes.i32
120 Ops.ADD dtypes.i32 [62, 119]
121 Ops.INDEX dtypes.f32 [48, 120]
122 Ops.LOAD dtypes.f32 [121]
123 Ops.CAST dtypes.i32 [0] dtypes.i32
124 Ops.ADD dtypes.i32 [82, 123]
125 Ops.INDEX dtypes.f32 [66, 124]
126 Ops.LOAD dtypes.f32 [125]
127 Ops.ADD dtypes.f32 [122, 126]
128 Ops.MUL dtypes.f32 [127, 87]
129 Ops.EXP2 dtypes.f32 [128]
130 Ops.ADD dtypes.f32 [117, 129]
131 Ops.CONST dtypes.weakint [] 12288
132 Ops.CAST dtypes.i32 [131] dtypes.i32
133 Ops.ADD dtypes.i32 [62, 132]
134 Ops.INDEX dtypes.f32 [48, 133]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.CONST dtypes.weakint [] 1024
137 Ops.CAST dtypes.i32 [136] dtypes.i32
138 Ops.ADD dtypes.i32 [82, 137]
139 Ops.INDEX dtypes.f32 [66, 138]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.ADD dtypes.f32 [135, 140]
142 Ops.MUL dtypes.f32 [141, 87]
143 Ops.EXP2 dtypes.f32 [142]
144 Ops.ADD dtypes.f32 [130, 143]
145 Ops.CONST dtypes.weakint [] 15360
146 Ops.CAST dtypes.i32 [145] dtypes.i32
147 Ops.ADD dtypes.i32 [62, 146]
148 Ops.INDEX dtypes.f32 [48, 147]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.CONST dtypes.weakint [] 1280
151 Ops.CAST dtypes.i32 [150] dtypes.i32
152 Ops.ADD dtypes.i32 [82, 151]
153 Ops.INDEX dtypes.f32 [66, 152]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.ADD dtypes.f32 [149, 154]
156 Ops.MUL dtypes.f32 [155, 87]
157 Ops.EXP2 dtypes.f32 [156]
158 Ops.ADD dtypes.f32 [144, 157]
159 Ops.CONST dtypes.weakint [] 18432
160 Ops.CAST dtypes.i32 [159] dtypes.i32
161 Ops.ADD dtypes.i32 [62, 160]
162 Ops.INDEX dtypes.f32 [48, 161]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.CONST dtypes.weakint [] 1536
165 Ops.CAST dtypes.i32 [164] dtypes.i32
166 Ops.ADD dtypes.i32 [82, 165]
167 Ops.INDEX dtypes.f32 [66, 166]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.ADD dtypes.f32 [163, 168]
170 Ops.MUL dtypes.f32 [169, 87]
171 Ops.EXP2 dtypes.f32 [170]
172 Ops.ADD dtypes.f32 [158, 171]
173 Ops.CONST dtypes.weakint [] 21504
174 Ops.CAST dtypes.i32 [173] dtypes.i32
175 Ops.ADD dtypes.i32 [62, 174]
176 Ops.INDEX dtypes.f32 [48, 175]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.CONST dtypes.weakint [] 1792
179 Ops.CAST dtypes.i32 [178] dtypes.i32
180 Ops.ADD dtypes.i32 [82, 179]
181 Ops.INDEX dtypes.f32 [66, 180]
182 Ops.LOAD dtypes.f32 [181]
183 Ops.ADD dtypes.f32 [177, 182]
184 Ops.MUL dtypes.f32 [183, 87]
185 Ops.EXP2 dtypes.f32 [184]
186 Ops.ADD dtypes.f32 [172, 185]
187 Ops.CONST dtypes.weakint [] 24576
188 Ops.CAST dtypes.i32 [187] dtypes.i32
189 Ops.ADD dtypes.i32 [62, 188]
190 Ops.INDEX dtypes.f32 [48, 189]
191 Ops.LOAD dtypes.f32 [190]
192 Ops.CONST dtypes.weakint [] 2048
193 Ops.CAST dtypes.i32 [192] dtypes.i32
194 Ops.ADD dtypes.i32 [82, 193]
195 Ops.INDEX dtypes.f32 [66, 194]
196 Ops.LOAD dtypes.f32 [195]
197 Ops.ADD dtypes.f32 [191, 196]
198 Ops.MUL dtypes.f32 [197, 87]
199 Ops.EXP2 dtypes.f32 [198]
200 Ops.ADD dtypes.f32 [186, 199]
201 Ops.CONST dtypes.weakint [] 27648
202 Ops.CAST dtypes.i32 [201] dtypes.i32
203 Ops.ADD dtypes.i32 [62, 202]
204 Ops.INDEX dtypes.f32 [48, 203]
205 Ops.LOAD dtypes.f32 [204]
206 Ops.CONST dtypes.weakint [] 2304
207 Ops.CAST dtypes.i32 [206] dtypes.i32
208 Ops.ADD dtypes.i32 [82, 207]
209 Ops.INDEX dtypes.f32 [66, 208]
210 Ops.LOAD dtypes.f32 [209]
211 Ops.ADD dtypes.f32 [205, 210]
212 Ops.MUL dtypes.f32 [211, 87]
213 Ops.EXP2 dtypes.f32 [212]
214 Ops.ADD dtypes.f32 [200, 213]
215 Ops.CONST dtypes.weakint [] 30720
216 Ops.CAST dtypes.i32 [215] dtypes.i32
217 Ops.ADD dtypes.i32 [62, 216]
218 Ops.INDEX dtypes.f32 [48, 217]
219 Ops.LOAD dtypes.f32 [218]
220 Ops.CONST dtypes.weakint [] 2560
221 Ops.CAST dtypes.i32 [220] dtypes.i32
222 Ops.ADD dtypes.i32 [82, 221]
223 Ops.INDEX dtypes.f32 [66, 222]
224 Ops.LOAD dtypes.f32 [223]
225 Ops.ADD dtypes.f32 [219, 224]
226 Ops.MUL dtypes.f32 [225, 87]
227 Ops.EXP2 dtypes.f32 [226]
228 Ops.ADD dtypes.f32 [214, 227]
229 Ops.CONST dtypes.weakint [] 33792
230 Ops.CAST dtypes.i32 [229] dtypes.i32
231 Ops.ADD dtypes.i32 [62, 230]
232 Ops.INDEX dtypes.f32 [48, 231]
233 Ops.LOAD dtypes.f32 [232]
234 Ops.CONST dtypes.weakint [] 2816
235 Ops.CAST dtypes.i32 [234] dtypes.i32
236 Ops.ADD dtypes.i32 [82, 235]
237 Ops.INDEX dtypes.f32 [66, 236]
238 Ops.LOAD dtypes.f32 [237]
239 Ops.ADD dtypes.f32 [233, 238]
240 Ops.MUL dtypes.f32 [239, 87]
241 Ops.EXP2 dtypes.f32 [240]
242 Ops.ADD dtypes.f32 [228, 241]
243 Ops.CONST dtypes.weakint [] 36864
244 Ops.CAST dtypes.i32 [243] dtypes.i32
245 Ops.ADD dtypes.i32 [62, 244]
246 Ops.INDEX dtypes.f32 [48, 245]
247 Ops.LOAD dtypes.f32 [246]
248 Ops.ADD dtypes.i32 [82, 91]
249 Ops.INDEX dtypes.f32 [66, 248]
250 Ops.LOAD dtypes.f32 [249]
251 Ops.ADD dtypes.f32 [247, 250]
252 Ops.MUL dtypes.f32 [251, 87]
253 Ops.EXP2 dtypes.f32 [252]
254 Ops.ADD dtypes.f32 [242, 253]
255 Ops.CONST dtypes.weakint [] 39936
256 Ops.CAST dtypes.i32 [255] dtypes.i32
257 Ops.ADD dtypes.i32 [62, 256]
258 Ops.INDEX dtypes.f32 [48, 257]
259 Ops.LOAD dtypes.f32 [258]
260 Ops.CONST dtypes.weakint [] 3328
261 Ops.CAST dtypes.i32 [260] dtypes.i32
262 Ops.ADD dtypes.i32 [82, 261]
263 Ops.INDEX dtypes.f32 [66, 262]
264 Ops.LOAD dtypes.f32 [263]
265 Ops.ADD dtypes.f32 [259, 264]
266 Ops.MUL dtypes.f32 [265, 87]
267 Ops.EXP2 dtypes.f32 [266]
268 Ops.ADD dtypes.f32 [254, 267]
269 Ops.CONST dtypes.weakint [] 43008
270 Ops.CAST dtypes.i32 [269] dtypes.i32
271 Ops.ADD dtypes.i32 [62, 270]
272 Ops.INDEX dtypes.f32 [48, 271]
273 Ops.LOAD dtypes.f32 [272]
274 Ops.CONST dtypes.weakint [] 3584
275 Ops.CAST dtypes.i32 [274] dtypes.i32
276 Ops.ADD dtypes.i32 [82, 275]
277 Ops.INDEX dtypes.f32 [66, 276]
278 Ops.LOAD dtypes.f32 [277]
279 Ops.ADD dtypes.f32 [273, 278]
280 Ops.MUL dtypes.f32 [279, 87]
281 Ops.EXP2 dtypes.f32 [280]
282 Ops.ADD dtypes.f32 [268, 281]
283 Ops.CONST dtypes.weakint [] 46080
284 Ops.CAST dtypes.i32 [283] dtypes.i32
285 Ops.ADD dtypes.i32 [62, 284]
286 Ops.INDEX dtypes.f32 [48, 285]
287 Ops.LOAD dtypes.f32 [286]
288 Ops.CONST dtypes.weakint [] 3840
289 Ops.CAST dtypes.i32 [288] dtypes.i32
290 Ops.ADD dtypes.i32 [82, 289]
291 Ops.INDEX dtypes.f32 [66, 290]
292 Ops.LOAD dtypes.f32 [291]
293 Ops.ADD dtypes.f32 [287, 292]
294 Ops.MUL dtypes.f32 [293, 87]
295 Ops.EXP2 dtypes.f32 [294]
296 Ops.ADD dtypes.f32 [282, 295]
297 Ops.ADD dtypes.f32 [46, 296]
298 Ops.STORE dtypes.void [45, 297]
299 Ops.END dtypes.void [298, 43]
300 Ops.END dtypes.void [299, 41]
301 Ops.AFTER dtypes.f32 [36, 300]
302 Ops.INDEX dtypes.f32 [301, 22]
303 Ops.LOAD dtypes.f32 [302]
304 Ops.ADD dtypes.f32 [35, 303]
305 Ops.STORE dtypes.void [34, 304]
306 Ops.END dtypes.void [305, 32]
307 Ops.AFTER dtypes.i32 [3, 306]
308 Ops.RANGE dtypes.i32 [307] (AxisType.WEAK, 105)
309 Ops.AFTER dtypes.f32 [19, 26, 308]
310 Ops.INDEX dtypes.f32 [309, 22]
311 Ops.LOAD dtypes.f32 [310]
312 Ops.BUFFER dtypes.f32 [95] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
313 Ops.SHL dtypes.i32 [8, 6]
314 Ops.ADD dtypes.i32 [313, 28]
315 Ops.INDEX dtypes.f32 [312, 314]
316 Ops.AFTER dtypes.f32 [27, 306]
317 Ops.INDEX dtypes.f32 [316, 22]
318 Ops.LOAD dtypes.f32 [317]
319 Ops.STORE dtypes.void [315, 318]
320 Ops.BARRIER dtypes.void [319]
321 Ops.AFTER dtypes.f32 [312, 320]
322 Ops.ADD dtypes.i32 [313, 308]
323 Ops.INDEX dtypes.f32 [321, 322]
324 Ops.LOAD dtypes.f32 [323]
325 Ops.ADD dtypes.f32 [311, 324]
326 Ops.STORE dtypes.void [310, 325]
327 Ops.END dtypes.void [326, 308]
328 Ops.AFTER dtypes.f32 [19, 327]
329 Ops.INDEX dtypes.f32 [328, 22]
330 Ops.LOAD dtypes.f32 [329]
331 Ops.CMPEQ dtypes.bool [28, 22]
332 Ops.STORE dtypes.void [17, 330, 331]
333 Ops.SINK dtypes.void [332] KernelInfo(name="r_3_16_16_16_64_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=5, arg=(16, AxisType.UPCAST))), optimized=True)
334 Ops.STORE dtypes.void [17, 330]
335 Ops.SINK dtypes.void [334] KernelInfo(name="r_3_16_16_16_64_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=5, arg=(16, AxisType.UPCAST))), estimates=Estimates(ops=201732096, lds=403537920, mem=67898368), optimized=True)
336 Ops.IF dtypes.void [331, 17]
337 Ops.ENDIF dtypes.void [336]
338 Ops.LINEAR dtypes.void [0, 1, 47, 48, 65, 66, 18, 19, 27, 36, 95, 312, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 21, 22, 24, 25, 28, 29, 30, 49, 50, 52, 53, 56, 59, 60, 67, 68, 71, 72, 74, 75, 78, 79, 80, 86, 87, 90, 91, 96, 104, 105, 109, 110, 118, 119, 123, 131, 132, 136, 137, 145, 146, 150, 151, 159, 160, 164, 165, 173, 174, 178, 179, 187, 188, 192, 193, 201, 202, 206, 207, 215, 216, 220, 221, 229, 230, 234, 235, 243, 244, 255, 256, 260, 261, 269, 270, 274, 275, 283, 284, 288, 289, 31, 32, 37, 38, 40, 51, 73, 39, 41, 42, 54, 55, 57, 58, 76, 77, 81, 43, 44, 45, 46, 61, 62, 63, 64, 69, 70, 82, 83, 84, 92, 93, 94, 97, 98, 99, 106, 107, 108, 111, 112, 113, 120, 121, 122, 124, 125, 126, 133, 134, 135, 138, 139, 140, 147, 148, 149, 152, 153, 154, 161, 162, 163, 166, 167, 168, 175, 176, 177, 180, 181, 182, 189, 190, 191, 194, 195, 196, 203, 204, 205, 208, 209, 210, 217, 218, 219, 222, 223, 224, 231, 232, 233, 236, 237, 238, 245, 246, 247, 248, 249, 250, 257, 258, 259, 262, 263, 264, 271, 272, 273, 276, 277, 278, 285, 286, 287, 290, 291, 292, 85, 88, 89, 100, 101, 102, 103, 114, 115, 116, 117, 127, 128, 129, 130, 141, 142, 143, 144, 155, 156, 157, 158, 169, 170, 171, 172, 183, 184, 185, 186, 197, 198, 199, 200, 211, 212, 213, 214, 225, 226, 227, 228, 239, 240, 241, 242, 251, 252, 253, 254, 265, 266, 267, 268, 279, 280, 281, 282, 293, 294, 295, 296, 297, 298, 299, 300, 33, 34, 35, 301, 302, 303, 304, 305, 306, 316, 317, 318, 20, 23, 307, 313, 314, 315, 319, 320, 321, 26, 308, 309, 310, 311, 322, 323, 324, 325, 326, 327, 328, 329, 330, 13, 14, 15, 16, 17, 331, 336, 334, 337, 335]
339 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, pure)) float __ocml_exp2_f32(float);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 256))) r_3_16_16_16_64_4_16(float* data0_768, float* data1_196608, float* data2_16777216) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  __attribute__((shared, aligned(16)))float buf3[256];\n  int gidx0 = __ockl_get_group_id(0); /* 16 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int gidx1 = __ockl_get_group_id(1); /* 3 */\n  int lidx1 = __ockl_get_local_id(1); /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    *(buf2+0) = 0.0f;\n    for (int Lidx0_256 = 0; Lidx0_256 < 4; Lidx0_256++) {\n      for (int Lidx1 = 0; Lidx1 < 4; Lidx1++) {\n        int alu3 = ((Lidx0*192)+(Lidx0_256*48)+(lidx1*3)+gidx1+(Lidx1*49152));\n        float val0 = (*(data1_196608+alu3));\n        int alu4 = (alu0+(Lidx1<<12)+((Lidx0<<20)+(Lidx0_256<<18)+(lidx1<<14)));\n        float val1 = (*(data2_16777216+alu4));\n        float val2 = (*(data1_196608+(alu3+3072)));\n        float val3 = (*(data2_16777216+(alu4+256)));\n        float val4 = (*(data1_196608+(alu3+6144)));\n        float val5 = (*(data2_16777216+(alu4+512)));\n        float val6 = (*(data1_196608+(alu3+9216)));\n        float val7 = (*(data2_16777216+(alu4+768)));\n        float val8 = (*(data1_196608+(alu3+12288)));\n        float val9 = (*(data2_16777216+(alu4+1024)));\n        float val10 = (*(data1_196608+(alu3+15360)));\n        float val11 = (*(data2_16777216+(alu4+1280)));\n        float val12 = (*(data1_196608+(alu3+18432)));\n        float val13 = (*(data2_16777216+(alu4+1536)));\n        float val14 = (*(data1_196608+(alu3+21504)));\n        float val15 = (*(data2_16777216+(alu4+1792)));\n        float val16 = (*(data1_196608+(alu3+24576)));\n        float val17 = (*(data2_16777216+(alu4+2048)));\n        float val18 = (*(data1_196608+(alu3+27648)));\n        float val19 = (*(data2_16777216+(alu4+2304)));\n        float val20 = (*(data1_196608+(alu3+30720)));\n        float val21 = (*(data2_16777216+(alu4+2560)));\n        float val22 = (*(data1_196608+(alu3+33792)));\n        float val23 = (*(data2_16777216+(alu4+2816)));\n        float val24 = (*(data1_196608+(alu3+36864)));\n        float val25 = (*(data2_16777216+(alu4+3072)));\n        float val26 = (*(data1_196608+(alu3+39936)));\n        float val27 = (*(data2_16777216+(alu4+3328)));\n        float val28 = (*(data1_196608+(alu3+43008)));\n        float val29 = (*(data2_16777216+(alu4+3584)));\n        float val30 = (*(data1_196608+(alu3+46080)));\n        float val31 = (*(data2_16777216+(alu4+3840)));\n        *(buf2+0) = ((*(buf2+0))+(__ocml_exp2_f32(((val0+val1)*1.4426950216293335f))+__ocml_exp2_f32(((val2+val3)*1.4426950216293335f))+__ocml_exp2_f32(((val4+val5)*1.4426950216293335f))+__ocml_exp2_f32(((val6+val7)*1.4426950216293335f))+__ocml_exp2_f32(((val8+val9)*1.4426950216293335f))+__ocml_exp2_f32(((val10+val11)*1.4426950216293335f))+__ocml_exp2_f32(((val12+val13)*1.4426950216293335f))+__ocml_exp2_f32(((val14+val15)*1.4426950216293335f))+__ocml_exp2_f32(((val16+val17)*1.4426950216293335f))+__ocml_exp2_f32(((val18+val19)*1.4426950216293335f))+__ocml_exp2_f32(((val20+val21)*1.4426950216293335f))+__ocml_exp2_f32(((val22+val23)*1.4426950216293335f))+__ocml_exp2_f32(((val24+val25)*1.4426950216293335f))+__ocml_exp2_f32(((val26+val27)*1.4426950216293335f))+__ocml_exp2_f32(((val28+val29)*1.4426950216293335f))+__ocml_exp2_f32(((val30+val31)*1.4426950216293335f))));\n      }\n    }\n    *(buf1+0) = ((*(buf1+0))+(*(buf2+0)));\n  }\n  int alu10 = (lidx0<<4);\n  *(buf3+(alu10+lidx1)) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx105 = 0; Lidx105 < 16; Lidx105++) {\n    float val32 = (*(buf3+(alu10+Lidx105)));\n    *(buf0+0) = ((*(buf0+0))+val32);\n  }\n  if ((lidx1==0)) {\n    *(data0_768+(alu0+(gidx1<<8))) = (*(buf0+0));\n  }\n}"
340 Ops.PROGRAM dtypes.void [335, 338, 339] ProgramInfo(global_size=(16, 3, 1), local_size=(16, 16, 1), params=(%1, %48, %66), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
341 Ops.SINK dtypes.void [333, 340]

