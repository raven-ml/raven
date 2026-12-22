# tolk D80 D141 D151 D571 golden=7a61e8aebaaf803de5d12cf9e754eaf7
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 64
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 4
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.SHRINK dtypes.i32 [2, 10, 9]
12 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
13 Ops.SHRINK dtypes.i32 [12, 10, 9]
14 Ops.LOAD dtypes.i32 [13]
15 Ops.CONST dtypes.weakint [] 0
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.i32 [14, 16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.INDEX dtypes.i32 [14, 19]
21 Ops.CONST dtypes.weakint [] 2
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.i32 [14, 22]
24 Ops.CONST dtypes.weakint [] 3
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.i32 [14, 25]
27 Ops.ADD dtypes.i32 [10, 9]
28 Ops.SHRINK dtypes.i32 [12, 27, 9]
29 Ops.LOAD dtypes.i32 [28]
30 Ops.INDEX dtypes.i32 [29, 16]
31 Ops.INDEX dtypes.i32 [29, 19]
32 Ops.INDEX dtypes.i32 [29, 22]
33 Ops.INDEX dtypes.i32 [29, 25]
34 Ops.CONST dtypes.weakint [] 8
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.ADD dtypes.i32 [10, 35]
37 Ops.SHRINK dtypes.i32 [12, 36, 9]
38 Ops.LOAD dtypes.i32 [37]
39 Ops.INDEX dtypes.i32 [38, 16]
40 Ops.INDEX dtypes.i32 [38, 19]
41 Ops.INDEX dtypes.i32 [38, 22]
42 Ops.INDEX dtypes.i32 [38, 25]
43 Ops.CONST dtypes.weakint [] 12
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.ADD dtypes.i32 [10, 44]
46 Ops.SHRINK dtypes.i32 [12, 45, 9]
47 Ops.LOAD dtypes.i32 [46]
48 Ops.INDEX dtypes.i32 [47, 16]
49 Ops.INDEX dtypes.i32 [47, 19]
50 Ops.INDEX dtypes.i32 [47, 22]
51 Ops.INDEX dtypes.i32 [47, 25]
52 Ops.STACK dtypes.i32 [17, 20, 23, 26, 30, 31, 32, 33, 39, 40, 41, 42, 48, 49, 50, 51]
53 Ops.CAST dtypes.i64 [52] dtypes.i64
54 Ops.CONST dtypes.weakint [] -1840700269
55 Ops.CAST dtypes.i64 [54] dtypes.i64
56 Ops.MUL dtypes.i64 [53, 55]
57 Ops.CAST dtypes.u64 [56] dtypes.u64
58 Ops.CONST dtypes.weakint [] 32
59 Ops.CAST dtypes.u64 [58] dtypes.u64
60 Ops.SHR dtypes.u64 [57, 59]
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.CAST dtypes.u32 [61] dtypes.u32
63 Ops.CAST dtypes.u32 [52] dtypes.u32
64 Ops.ADD dtypes.u32 [62, 63]
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.SHR dtypes.i32 [65, 22]
67 Ops.CONST dtypes.weakint [] 31
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.SHR dtypes.i32 [52, 68]
70 Ops.SUB dtypes.i32 [66, 69]
71 Ops.CAST dtypes.u32 [70] dtypes.u32
72 Ops.CONST dtypes.weakint [] 4294967289
73 Ops.CAST dtypes.u32 [72] dtypes.u32
74 Ops.MUL dtypes.u32 [71, 73]
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.CAST dtypes.u32 [75] dtypes.u32
77 Ops.ADD dtypes.u32 [63, 76]
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.CMPNE dtypes.bool [78, 16]
80 Ops.CMPLT dtypes.bool [52, 16]
81 Ops.AND dtypes.bool [79, 80]
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.SUB dtypes.i32 [70, 82]
84 Ops.CAST dtypes.u32 [83] dtypes.u32
85 Ops.PARAM dtypes.i32 [1] ParamArg(slot=2, dtype=dtypes.i32)
86 Ops.SHRINK dtypes.i32 [85, 10, 9]
87 Ops.LOAD dtypes.i32 [86]
88 Ops.INDEX dtypes.i32 [87, 16]
89 Ops.INDEX dtypes.i32 [87, 19]
90 Ops.INDEX dtypes.i32 [87, 22]
91 Ops.INDEX dtypes.i32 [87, 25]
92 Ops.SHRINK dtypes.i32 [85, 27, 9]
93 Ops.LOAD dtypes.i32 [92]
94 Ops.INDEX dtypes.i32 [93, 16]
95 Ops.INDEX dtypes.i32 [93, 19]
96 Ops.INDEX dtypes.i32 [93, 22]
97 Ops.INDEX dtypes.i32 [93, 25]
98 Ops.SHRINK dtypes.i32 [85, 36, 9]
99 Ops.LOAD dtypes.i32 [98]
100 Ops.INDEX dtypes.i32 [99, 16]
101 Ops.INDEX dtypes.i32 [99, 19]
102 Ops.INDEX dtypes.i32 [99, 22]
103 Ops.INDEX dtypes.i32 [99, 25]
104 Ops.SHRINK dtypes.i32 [85, 45, 9]
105 Ops.LOAD dtypes.i32 [104]
106 Ops.INDEX dtypes.i32 [105, 16]
107 Ops.INDEX dtypes.i32 [105, 19]
108 Ops.INDEX dtypes.i32 [105, 22]
109 Ops.INDEX dtypes.i32 [105, 25]
110 Ops.STACK dtypes.i32 [88, 89, 90, 91, 94, 95, 96, 97, 100, 101, 102, 103, 106, 107, 108, 109]
111 Ops.CAST dtypes.u32 [110] dtypes.u32
112 Ops.CAST dtypes.i64 [110] dtypes.i64
113 Ops.CONST dtypes.weakint [] 1717986919
114 Ops.CAST dtypes.i64 [113] dtypes.i64
115 Ops.MUL dtypes.i64 [112, 114]
116 Ops.CAST dtypes.u64 [115] dtypes.u64
117 Ops.SHR dtypes.u64 [116, 59]
118 Ops.CAST dtypes.i32 [117] dtypes.i32
119 Ops.SHR dtypes.i32 [118, 19]
120 Ops.SHR dtypes.i32 [110, 68]
121 Ops.SUB dtypes.i32 [119, 120]
122 Ops.CAST dtypes.u32 [121] dtypes.u32
123 Ops.CONST dtypes.weakint [] 4294967291
124 Ops.CAST dtypes.u32 [123] dtypes.u32
125 Ops.MUL dtypes.u32 [122, 124]
126 Ops.CAST dtypes.i32 [125] dtypes.i32
127 Ops.CAST dtypes.u32 [126] dtypes.u32
128 Ops.ADD dtypes.u32 [111, 127]
129 Ops.CAST dtypes.i32 [128] dtypes.i32
130 Ops.CAST dtypes.u32 [129] dtypes.u32
131 Ops.CMPNE dtypes.bool [129, 16]
132 Ops.CMPLT dtypes.bool [110, 16]
133 Ops.AND dtypes.bool [131, 132]
134 Ops.CONST dtypes.weakint [] 5
135 Ops.CAST dtypes.i32 [134] dtypes.i32
136 Ops.WHERE dtypes.i32 [133, 135, 16]
137 Ops.CAST dtypes.u32 [136] dtypes.u32
138 Ops.ADD dtypes.u32 [130, 137]
139 Ops.CAST dtypes.i32 [138] dtypes.i32
140 Ops.CAST dtypes.u32 [139] dtypes.u32
141 Ops.ADD dtypes.u32 [84, 140]
142 Ops.CAST dtypes.i32 [141] dtypes.i32
143 Ops.INDEX dtypes.i32 [142, 16]
144 Ops.INDEX dtypes.i32 [142, 19]
145 Ops.INDEX dtypes.i32 [142, 22]
146 Ops.INDEX dtypes.i32 [142, 25]
147 Ops.STACK dtypes.i32 [143, 144, 145, 146]
148 Ops.STORE dtypes.void [11, 147]
149 Ops.SHRINK dtypes.i32 [2, 27, 9]
150 Ops.INDEX dtypes.i32 [142, 9]
151 Ops.INDEX dtypes.i32 [142, 135]
152 Ops.CONST dtypes.weakint [] 6
153 Ops.CAST dtypes.i32 [152] dtypes.i32
154 Ops.INDEX dtypes.i32 [142, 153]
155 Ops.CONST dtypes.weakint [] 7
156 Ops.CAST dtypes.i32 [155] dtypes.i32
157 Ops.INDEX dtypes.i32 [142, 156]
158 Ops.STACK dtypes.i32 [150, 151, 154, 157]
159 Ops.STORE dtypes.void [149, 158]
160 Ops.SHRINK dtypes.i32 [2, 36, 9]
161 Ops.INDEX dtypes.i32 [142, 35]
162 Ops.CONST dtypes.weakint [] 9
163 Ops.CAST dtypes.i32 [162] dtypes.i32
164 Ops.INDEX dtypes.i32 [142, 163]
165 Ops.CONST dtypes.weakint [] 10
166 Ops.CAST dtypes.i32 [165] dtypes.i32
167 Ops.INDEX dtypes.i32 [142, 166]
168 Ops.CONST dtypes.weakint [] 11
169 Ops.CAST dtypes.i32 [168] dtypes.i32
170 Ops.INDEX dtypes.i32 [142, 169]
171 Ops.STACK dtypes.i32 [161, 164, 167, 170]
172 Ops.STORE dtypes.void [160, 171]
173 Ops.SHRINK dtypes.i32 [2, 45, 9]
174 Ops.INDEX dtypes.i32 [142, 44]
175 Ops.CONST dtypes.weakint [] 13
176 Ops.CAST dtypes.i32 [175] dtypes.i32
177 Ops.INDEX dtypes.i32 [142, 176]
178 Ops.CONST dtypes.weakint [] 14
179 Ops.CAST dtypes.i32 [178] dtypes.i32
180 Ops.INDEX dtypes.i32 [142, 179]
181 Ops.CONST dtypes.weakint [] 15
182 Ops.CAST dtypes.i32 [181] dtypes.i32
183 Ops.INDEX dtypes.i32 [142, 182]
184 Ops.STACK dtypes.i32 [174, 177, 180, 183]
185 Ops.STORE dtypes.void [173, 184]
186 Ops.AFTER dtypes.void [0, 148, 159, 172, 185]
187 Ops.END dtypes.void [186, 6]
188 Ops.SINK dtypes.void [187] KernelInfo(name="E_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), optimized=True, split=(4, 3, 4))
189 Ops.CONST dtypes.weakint [] 40
190 Ops.PARAM dtypes.u8 [189] ParamArg(slot=0, dtype=dtypes.u8, name="args")
191 Ops.BITCAST dtypes.u64 [190] dtypes.u64
192 Ops.INDEX dtypes.u64 [191, 16]
193 Ops.LOAD dtypes.u64 [192]
194 Ops.REFPARAM dtypes.i32 [1, 193] ParamArg(slot=0, dtype=dtypes.i32)
195 Ops.BITCAST dtypes.i32 [190] dtypes.i32
196 Ops.INDEX dtypes.i32 [195, 153]
197 Ops.LOAD dtypes.i32 [196]
198 Ops.INDEX dtypes.i32 [195, 156]
199 Ops.LOAD dtypes.i32 [198]
200 Ops.SUB dtypes.i32 [199, 197]
201 Ops.RANGE dtypes.i32 [200] (AxisType.WEAK, 0)
202 Ops.ADD dtypes.i32 [197, 201]
203 Ops.SHL dtypes.i32 [202, 9]
204 Ops.SHRINK dtypes.i32 [194, 203, 9]
205 Ops.INDEX dtypes.u64 [191, 19]
206 Ops.LOAD dtypes.u64 [205]
207 Ops.REFPARAM dtypes.i32 [1, 206] ParamArg(slot=1, dtype=dtypes.i32)
208 Ops.SHRINK dtypes.i32 [207, 203, 9]
209 Ops.LOAD dtypes.i32 [208]
210 Ops.INDEX dtypes.i32 [209, 16]
211 Ops.INDEX dtypes.i32 [209, 19]
212 Ops.INDEX dtypes.i32 [209, 22]
213 Ops.INDEX dtypes.i32 [209, 25]
214 Ops.ADD dtypes.i32 [203, 9]
215 Ops.SHRINK dtypes.i32 [207, 214, 9]
216 Ops.LOAD dtypes.i32 [215]
217 Ops.INDEX dtypes.i32 [216, 16]
218 Ops.INDEX dtypes.i32 [216, 19]
219 Ops.INDEX dtypes.i32 [216, 22]
220 Ops.INDEX dtypes.i32 [216, 25]
221 Ops.ADD dtypes.i32 [203, 35]
222 Ops.SHRINK dtypes.i32 [207, 221, 9]
223 Ops.LOAD dtypes.i32 [222]
224 Ops.INDEX dtypes.i32 [223, 16]
225 Ops.INDEX dtypes.i32 [223, 19]
226 Ops.INDEX dtypes.i32 [223, 22]
227 Ops.INDEX dtypes.i32 [223, 25]
228 Ops.ADD dtypes.i32 [203, 44]
229 Ops.SHRINK dtypes.i32 [207, 228, 9]
230 Ops.LOAD dtypes.i32 [229]
231 Ops.INDEX dtypes.i32 [230, 16]
232 Ops.INDEX dtypes.i32 [230, 19]
233 Ops.INDEX dtypes.i32 [230, 22]
234 Ops.INDEX dtypes.i32 [230, 25]
235 Ops.STACK dtypes.i32 [210, 211, 212, 213, 217, 218, 219, 220, 224, 225, 226, 227, 231, 232, 233, 234]
236 Ops.CAST dtypes.i64 [235] dtypes.i64
237 Ops.MUL dtypes.i64 [236, 55]
238 Ops.CAST dtypes.u64 [237] dtypes.u64
239 Ops.SHR dtypes.u64 [238, 59]
240 Ops.CAST dtypes.i32 [239] dtypes.i32
241 Ops.CAST dtypes.u32 [240] dtypes.u32
242 Ops.CAST dtypes.u32 [235] dtypes.u32
243 Ops.ADD dtypes.u32 [241, 242]
244 Ops.CAST dtypes.i32 [243] dtypes.i32
245 Ops.SHR dtypes.i32 [244, 22]
246 Ops.SHR dtypes.i32 [235, 68]
247 Ops.SUB dtypes.i32 [245, 246]
248 Ops.CAST dtypes.u32 [247] dtypes.u32
249 Ops.MUL dtypes.u32 [248, 73]
250 Ops.CAST dtypes.i32 [249] dtypes.i32
251 Ops.CAST dtypes.u32 [250] dtypes.u32
252 Ops.ADD dtypes.u32 [242, 251]
253 Ops.CAST dtypes.i32 [252] dtypes.i32
254 Ops.CMPNE dtypes.bool [253, 16]
255 Ops.CMPLT dtypes.bool [235, 16]
256 Ops.AND dtypes.bool [254, 255]
257 Ops.CAST dtypes.i32 [256] dtypes.i32
258 Ops.SUB dtypes.i32 [247, 257]
259 Ops.CAST dtypes.u32 [258] dtypes.u32
260 Ops.INDEX dtypes.u64 [191, 22]
261 Ops.LOAD dtypes.u64 [260]
262 Ops.REFPARAM dtypes.i32 [1, 261] ParamArg(slot=2, dtype=dtypes.i32)
263 Ops.SHRINK dtypes.i32 [262, 203, 9]
264 Ops.LOAD dtypes.i32 [263]
265 Ops.INDEX dtypes.i32 [264, 16]
266 Ops.INDEX dtypes.i32 [264, 19]
267 Ops.INDEX dtypes.i32 [264, 22]
268 Ops.INDEX dtypes.i32 [264, 25]
269 Ops.SHRINK dtypes.i32 [262, 214, 9]
270 Ops.LOAD dtypes.i32 [269]
271 Ops.INDEX dtypes.i32 [270, 16]
272 Ops.INDEX dtypes.i32 [270, 19]
273 Ops.INDEX dtypes.i32 [270, 22]
274 Ops.INDEX dtypes.i32 [270, 25]
275 Ops.SHRINK dtypes.i32 [262, 221, 9]
276 Ops.LOAD dtypes.i32 [275]
277 Ops.INDEX dtypes.i32 [276, 16]
278 Ops.INDEX dtypes.i32 [276, 19]
279 Ops.INDEX dtypes.i32 [276, 22]
280 Ops.INDEX dtypes.i32 [276, 25]
281 Ops.SHRINK dtypes.i32 [262, 228, 9]
282 Ops.LOAD dtypes.i32 [281]
283 Ops.INDEX dtypes.i32 [282, 16]
284 Ops.INDEX dtypes.i32 [282, 19]
285 Ops.INDEX dtypes.i32 [282, 22]
286 Ops.INDEX dtypes.i32 [282, 25]
287 Ops.STACK dtypes.i32 [265, 266, 267, 268, 271, 272, 273, 274, 277, 278, 279, 280, 283, 284, 285, 286]
288 Ops.CAST dtypes.u32 [287] dtypes.u32
289 Ops.CAST dtypes.i64 [287] dtypes.i64
290 Ops.MUL dtypes.i64 [289, 114]
291 Ops.CAST dtypes.u64 [290] dtypes.u64
292 Ops.SHR dtypes.u64 [291, 59]
293 Ops.CAST dtypes.i32 [292] dtypes.i32
294 Ops.SHR dtypes.i32 [293, 19]
295 Ops.SHR dtypes.i32 [287, 68]
296 Ops.SUB dtypes.i32 [294, 295]
297 Ops.CAST dtypes.u32 [296] dtypes.u32
298 Ops.MUL dtypes.u32 [297, 124]
299 Ops.CAST dtypes.i32 [298] dtypes.i32
300 Ops.CAST dtypes.u32 [299] dtypes.u32
301 Ops.ADD dtypes.u32 [288, 300]
302 Ops.CAST dtypes.i32 [301] dtypes.i32
303 Ops.CAST dtypes.u32 [302] dtypes.u32
304 Ops.CMPNE dtypes.bool [302, 16]
305 Ops.CMPLT dtypes.bool [287, 16]
306 Ops.AND dtypes.bool [304, 305]
307 Ops.WHERE dtypes.i32 [306, 135, 16]
308 Ops.CAST dtypes.u32 [307] dtypes.u32
309 Ops.ADD dtypes.u32 [303, 308]
310 Ops.CAST dtypes.i32 [309] dtypes.i32
311 Ops.CAST dtypes.u32 [310] dtypes.u32
312 Ops.ADD dtypes.u32 [259, 311]
313 Ops.CAST dtypes.i32 [312] dtypes.i32
314 Ops.INDEX dtypes.i32 [313, 16]
315 Ops.INDEX dtypes.i32 [313, 19]
316 Ops.INDEX dtypes.i32 [313, 22]
317 Ops.INDEX dtypes.i32 [313, 25]
318 Ops.STACK dtypes.i32 [314, 315, 316, 317]
319 Ops.STORE dtypes.void [204, 318]
320 Ops.SHRINK dtypes.i32 [194, 214, 9]
321 Ops.INDEX dtypes.i32 [313, 9]
322 Ops.INDEX dtypes.i32 [313, 135]
323 Ops.INDEX dtypes.i32 [313, 153]
324 Ops.INDEX dtypes.i32 [313, 156]
325 Ops.STACK dtypes.i32 [321, 322, 323, 324]
326 Ops.STORE dtypes.void [320, 325]
327 Ops.SHRINK dtypes.i32 [194, 221, 9]
328 Ops.INDEX dtypes.i32 [313, 35]
329 Ops.INDEX dtypes.i32 [313, 163]
330 Ops.INDEX dtypes.i32 [313, 166]
331 Ops.INDEX dtypes.i32 [313, 169]
332 Ops.STACK dtypes.i32 [328, 329, 330, 331]
333 Ops.STORE dtypes.void [327, 332]
334 Ops.SHRINK dtypes.i32 [194, 228, 9]
335 Ops.INDEX dtypes.i32 [313, 44]
336 Ops.INDEX dtypes.i32 [313, 176]
337 Ops.INDEX dtypes.i32 [313, 179]
338 Ops.INDEX dtypes.i32 [313, 182]
339 Ops.STACK dtypes.i32 [335, 336, 337, 338]
340 Ops.STORE dtypes.void [334, 339]
341 Ops.AFTER dtypes.void [0, 319, 326, 333, 340]
342 Ops.END dtypes.void [341, 201]
343 Ops.SINK dtypes.void [342] KernelInfo(name="E_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=1600, lds=768, mem=768), optimized=True, split=(4, 3, 4))
344 Ops.LINEAR dtypes.void [189, 190, 191, 15, 16, 192, 193, 195, 152, 153, 196, 197, 155, 156, 198, 199, 18, 19, 205, 206, 21, 22, 260, 261, 0, 1, 194, 200, 8, 9, 207, 24, 25, 34, 35, 43, 44, 54, 55, 58, 59, 67, 68, 72, 73, 262, 113, 114, 123, 124, 134, 135, 162, 163, 165, 166, 168, 169, 175, 176, 178, 179, 181, 182, 201, 202, 203, 208, 209, 214, 215, 216, 221, 222, 223, 228, 229, 230, 263, 264, 269, 270, 275, 276, 281, 282, 204, 210, 211, 212, 213, 217, 218, 219, 220, 224, 225, 226, 227, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 265, 266, 267, 268, 271, 272, 273, 274, 277, 278, 279, 280, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 320, 321, 322, 323, 324, 325, 327, 328, 329, 330, 331, 332, 334, 335, 336, 337, 338, 339, 319, 326, 333, 340, 341, 342, 343]
345 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef long long16 __attribute__((aligned(8),ext_vector_type(16)));\ntypedef unsigned long unsigned_long16 __attribute__((aligned(8),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    int4 val5 = (*((int4*)((((int*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    int4 val6 = (*((int4*)((((int*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    int4 val7 = (*((int4*)((((int*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    int4 val8 = (*((int4*)((((int*)(val3))+alu3))));\n    int4 val9 = (*((int4*)((((int*)(val4))+alu0))));\n    int4 val10 = (*((int4*)((((int*)(val4))+alu1))));\n    int4 val11 = (*((int4*)((((int*)(val4))+alu2))));\n    int4 val12 = (*((int4*)((((int*)(val4))+alu3))));\n    int16 cast0 = (int16){val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3]};\n    long16 cast1 = __builtin_convertvector(cast0, long16);\n    unsigned_long16 cast2 = __builtin_convertvector((cast1*-1840700269l), unsigned_long16);\n    int16 cast3 = __builtin_convertvector((cast2>>32ul), int16);\n    unsigned_int16 cast4 = __builtin_convertvector(cast3, unsigned_int16);\n    unsigned_int16 cast5 = __builtin_convertvector(cast0, unsigned_int16);\n    int16 cast6 = __builtin_convertvector((cast4+cast5), int16);\n    int16 alu4 = ((cast6>>2)-(cast0>>31));\n    unsigned_int16 cast7 = __builtin_convertvector(alu4, unsigned_int16);\n    int16 cast8 = __builtin_convertvector((cast7*4294967289u), int16);\n    unsigned_int16 cast9 = __builtin_convertvector(cast8, unsigned_int16);\n    int16 cast10 = __builtin_convertvector((cast5+cast9), int16);\n    int16 cast11 = __builtin_convertvector((((cast10!=0)&(cast0<0))&1), int16);\n    unsigned_int16 cast12 = __builtin_convertvector((alu4-cast11), unsigned_int16);\n    int16 cast13 = (int16){val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3],val11[0],val11[1],val11[2],val11[3],val12[0],val12[1],val12[2],val12[3]};\n    unsigned_int16 cast14 = __builtin_convertvector(cast13, unsigned_int16);\n    long16 cast15 = __builtin_convertvector(cast13, long16);\n    unsigned_long16 cast16 = __builtin_convertvector((cast15*1717986919l), unsigned_long16);\n    int16 cast17 = __builtin_convertvector((cast16>>32ul), int16);\n    unsigned_int16 cast18 = __builtin_convertvector(((cast17>>1)-(cast13>>31)), unsigned_int16);\n    int16 cast19 = __builtin_convertvector((cast18*4294967291u), int16);\n    unsigned_int16 cast20 = __builtin_convertvector(cast19, unsigned_int16);\n    int16 cast21 = __builtin_convertvector((cast14+cast20), int16);\n    unsigned_int16 cast22 = __builtin_convertvector(cast21, unsigned_int16);\n    int16 alu5 = (((cast21!=0)&(cast13<0))?((int16)(5)):0);\n    unsigned_int16 cast23 = __builtin_convertvector(alu5, unsigned_int16);\n    int16 cast24 = __builtin_convertvector((cast22+cast23), int16);\n    unsigned_int16 cast25 = __builtin_convertvector(cast24, unsigned_int16);\n    int16 cast26 = __builtin_convertvector((cast12+cast25), int16);\n    *((int4*)((((int*)(val0))+alu0))) = ((int4)__builtin_shufflevector(cast26, cast26, 0, 1, 2, 3));\n    *((int4*)((((int*)(val0))+alu1))) = ((int4)__builtin_shufflevector(cast26, cast26, 4, 5, 6, 7));\n    *((int4*)((((int*)(val0))+alu2))) = ((int4)__builtin_shufflevector(cast26, cast26, 8, 9, 10, 11));\n    *((int4*)((((int*)(val0))+alu3))) = ((int4)__builtin_shufflevector(cast26, cast26, 12, 13, 14, 15));\n  }\n}\n"
346 Ops.PROGRAM dtypes.void [343, 344, 345] ProgramInfo(global_size=(4, 1, 1), params=(%2, %12, %85, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
347 Ops.SINK dtypes.void [188, 346]

