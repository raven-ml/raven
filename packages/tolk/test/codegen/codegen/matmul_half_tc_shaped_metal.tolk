# tolk D89 golden=9b7d1a447ba30ceb7e440125ffd939d0
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 4096
2 Ops.PARAM dtypes.f16 [1] ParamArg(slot=0, dtype=dtypes.f16)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHR dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 8
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.CONST dtypes.weakint [] 1
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SHR dtypes.i32 [5, 13]
15 Ops.CONST dtypes.weakint [] 3
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.AND dtypes.i32 [14, 16]
18 Ops.CONST dtypes.weakint [] 6
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.SHL dtypes.i32 [17, 19]
21 Ops.ADD dtypes.i32 [11, 20]
22 Ops.SPECIAL dtypes.i32 [10] "gidx1"
23 Ops.CONST dtypes.weakint [] 9
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [22, 24]
26 Ops.ADD dtypes.i32 [21, 25]
27 Ops.SHR dtypes.i32 [5, 16]
28 Ops.AND dtypes.i32 [27, 13]
29 Ops.CONST dtypes.weakint [] 2
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.SHL dtypes.i32 [28, 30]
32 Ops.SPECIAL dtypes.i32 [10] "gidx0"
33 Ops.SHL dtypes.i32 [32, 16]
34 Ops.ADD dtypes.i32 [31, 33]
35 Ops.AND dtypes.i32 [5, 13]
36 Ops.SHL dtypes.i32 [35, 13]
37 Ops.ADD dtypes.i32 [34, 36]
38 Ops.ADD dtypes.i32 [26, 37]
39 Ops.SHRINK dtypes.f16 [2, 38, 30]
40 Ops.BUFFER dtypes.f32 [29] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
41 Ops.AFTER dtypes.f32 [40, 5, 22, 32]
42 Ops.CONST dtypes.weakint [] 0
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.INDEX dtypes.f32 [41, 43]
45 Ops.CONST dtypes.weakfloat [] 0.0
46 Ops.CAST dtypes.f32 [45] dtypes.f32
47 Ops.STORE dtypes.void [44, 46]
48 Ops.INDEX dtypes.f32 [41, 13]
49 Ops.STORE dtypes.void [48, 46]
50 Ops.RANGE dtypes.i32 [10] (AxisType.WEAK, 0)
51 Ops.AFTER dtypes.f32 [40, 47, 49, 50]
52 Ops.INDEX dtypes.f32 [51, 43]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.PARAM dtypes.f16 [1] ParamArg(slot=1, dtype=dtypes.f16)
55 Ops.SHL dtypes.i32 [50, 16]
56 Ops.ADD dtypes.i32 [26, 55]
57 Ops.SHRINK dtypes.f16 [54, 56, 7]
58 Ops.LOAD dtypes.f16 [57]
59 Ops.INDEX dtypes.f16 [58, 43]
60 Ops.PARAM dtypes.f16 [1] ParamArg(slot=2, dtype=dtypes.f16)
61 Ops.SHL dtypes.i32 [50, 24]
62 Ops.ADD dtypes.i32 [37, 61]
63 Ops.SHRINK dtypes.f16 [60, 62, 30]
64 Ops.LOAD dtypes.f16 [63]
65 Ops.INDEX dtypes.f16 [64, 43]
66 Ops.MUL dtypes.f16 [59, 65]
67 Ops.CAST dtypes.f32 [66] dtypes.f32
68 Ops.INDEX dtypes.f16 [58, 13]
69 Ops.CONST dtypes.weakint [] 64
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.ADD dtypes.i32 [62, 70]
72 Ops.SHRINK dtypes.f16 [60, 71, 30]
73 Ops.LOAD dtypes.f16 [72]
74 Ops.INDEX dtypes.f16 [73, 43]
75 Ops.MUL dtypes.f16 [68, 74]
76 Ops.CAST dtypes.f32 [75] dtypes.f32
77 Ops.ADD dtypes.f32 [67, 76]
78 Ops.INDEX dtypes.f16 [58, 30]
79 Ops.CONST dtypes.weakint [] 128
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.ADD dtypes.i32 [62, 80]
82 Ops.SHRINK dtypes.f16 [60, 81, 30]
83 Ops.LOAD dtypes.f16 [82]
84 Ops.INDEX dtypes.f16 [83, 43]
85 Ops.MUL dtypes.f16 [78, 84]
86 Ops.CAST dtypes.f32 [85] dtypes.f32
87 Ops.ADD dtypes.f32 [77, 86]
88 Ops.INDEX dtypes.f16 [58, 16]
89 Ops.CONST dtypes.weakint [] 192
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.ADD dtypes.i32 [62, 90]
92 Ops.SHRINK dtypes.f16 [60, 91, 30]
93 Ops.LOAD dtypes.f16 [92]
94 Ops.INDEX dtypes.f16 [93, 43]
95 Ops.MUL dtypes.f16 [88, 94]
96 Ops.CAST dtypes.f32 [95] dtypes.f32
97 Ops.ADD dtypes.f32 [87, 96]
98 Ops.ADD dtypes.i32 [56, 7]
99 Ops.SHRINK dtypes.f16 [54, 98, 7]
100 Ops.LOAD dtypes.f16 [99]
101 Ops.INDEX dtypes.f16 [100, 43]
102 Ops.CONST dtypes.weakint [] 256
103 Ops.CAST dtypes.i32 [102] dtypes.i32
104 Ops.ADD dtypes.i32 [62, 103]
105 Ops.SHRINK dtypes.f16 [60, 104, 30]
106 Ops.LOAD dtypes.f16 [105]
107 Ops.INDEX dtypes.f16 [106, 43]
108 Ops.MUL dtypes.f16 [101, 107]
109 Ops.CAST dtypes.f32 [108] dtypes.f32
110 Ops.ADD dtypes.f32 [97, 109]
111 Ops.INDEX dtypes.f16 [100, 13]
112 Ops.CONST dtypes.weakint [] 320
113 Ops.CAST dtypes.i32 [112] dtypes.i32
114 Ops.ADD dtypes.i32 [62, 113]
115 Ops.SHRINK dtypes.f16 [60, 114, 30]
116 Ops.LOAD dtypes.f16 [115]
117 Ops.INDEX dtypes.f16 [116, 43]
118 Ops.MUL dtypes.f16 [111, 117]
119 Ops.CAST dtypes.f32 [118] dtypes.f32
120 Ops.ADD dtypes.f32 [110, 119]
121 Ops.INDEX dtypes.f16 [100, 30]
122 Ops.CONST dtypes.weakint [] 384
123 Ops.CAST dtypes.i32 [122] dtypes.i32
124 Ops.ADD dtypes.i32 [62, 123]
125 Ops.SHRINK dtypes.f16 [60, 124, 30]
126 Ops.LOAD dtypes.f16 [125]
127 Ops.INDEX dtypes.f16 [126, 43]
128 Ops.MUL dtypes.f16 [121, 127]
129 Ops.CAST dtypes.f32 [128] dtypes.f32
130 Ops.ADD dtypes.f32 [120, 129]
131 Ops.INDEX dtypes.f16 [100, 16]
132 Ops.CONST dtypes.weakint [] 448
133 Ops.CAST dtypes.i32 [132] dtypes.i32
134 Ops.ADD dtypes.i32 [62, 133]
135 Ops.SHRINK dtypes.f16 [60, 134, 30]
136 Ops.LOAD dtypes.f16 [135]
137 Ops.INDEX dtypes.f16 [136, 43]
138 Ops.MUL dtypes.f16 [131, 137]
139 Ops.CAST dtypes.f32 [138] dtypes.f32
140 Ops.ADD dtypes.f32 [130, 139]
141 Ops.ADD dtypes.f32 [53, 140]
142 Ops.STORE dtypes.void [52, 141]
143 Ops.INDEX dtypes.f32 [51, 13]
144 Ops.LOAD dtypes.f32 [143]
145 Ops.INDEX dtypes.f16 [64, 13]
146 Ops.MUL dtypes.f16 [59, 145]
147 Ops.CAST dtypes.f32 [146] dtypes.f32
148 Ops.INDEX dtypes.f16 [73, 13]
149 Ops.MUL dtypes.f16 [68, 148]
150 Ops.CAST dtypes.f32 [149] dtypes.f32
151 Ops.ADD dtypes.f32 [147, 150]
152 Ops.INDEX dtypes.f16 [83, 13]
153 Ops.MUL dtypes.f16 [78, 152]
154 Ops.CAST dtypes.f32 [153] dtypes.f32
155 Ops.ADD dtypes.f32 [151, 154]
156 Ops.INDEX dtypes.f16 [93, 13]
157 Ops.MUL dtypes.f16 [88, 156]
158 Ops.CAST dtypes.f32 [157] dtypes.f32
159 Ops.ADD dtypes.f32 [155, 158]
160 Ops.INDEX dtypes.f16 [106, 13]
161 Ops.MUL dtypes.f16 [101, 160]
162 Ops.CAST dtypes.f32 [161] dtypes.f32
163 Ops.ADD dtypes.f32 [159, 162]
164 Ops.INDEX dtypes.f16 [116, 13]
165 Ops.MUL dtypes.f16 [111, 164]
166 Ops.CAST dtypes.f32 [165] dtypes.f32
167 Ops.ADD dtypes.f32 [163, 166]
168 Ops.INDEX dtypes.f16 [126, 13]
169 Ops.MUL dtypes.f16 [121, 168]
170 Ops.CAST dtypes.f32 [169] dtypes.f32
171 Ops.ADD dtypes.f32 [167, 170]
172 Ops.INDEX dtypes.f16 [136, 13]
173 Ops.MUL dtypes.f16 [131, 172]
174 Ops.CAST dtypes.f32 [173] dtypes.f32
175 Ops.ADD dtypes.f32 [171, 174]
176 Ops.ADD dtypes.f32 [144, 175]
177 Ops.STORE dtypes.void [143, 176]
178 Ops.AFTER dtypes.void [0, 142, 177]
179 Ops.END dtypes.void [178, 50]
180 Ops.AFTER dtypes.f32 [40, 179]
181 Ops.INDEX dtypes.f32 [180, 43]
182 Ops.LOAD dtypes.f32 [181]
183 Ops.CAST dtypes.f16 [182] dtypes.f16
184 Ops.INDEX dtypes.f32 [180, 13]
185 Ops.LOAD dtypes.f32 [184]
186 Ops.CAST dtypes.f16 [185] dtypes.f16
187 Ops.STACK dtypes.f16 [183, 186]
188 Ops.STORE dtypes.void [39, 187]
189 Ops.AFTER dtypes.void [0, 188]
190 Ops.SINK dtypes.void [189] KernelInfo(name="r_8_8_32_2_8_2_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),), optimized=True)
191 Ops.CONST dtypes.weakint [] 24
192 Ops.PARAM dtypes.u8 [191] ParamArg(slot=0, dtype=dtypes.u8, name="args")
193 Ops.BITCAST dtypes.u64 [192] dtypes.u64
194 Ops.INDEX dtypes.u64 [193, 43]
195 Ops.LOAD dtypes.u64 [194]
196 Ops.REFPARAM dtypes.f16 [1, 195] ParamArg(slot=0, dtype=dtypes.f16)
197 Ops.SHRINK dtypes.f16 [196, 38, 30]
198 Ops.INDEX dtypes.u64 [193, 13]
199 Ops.LOAD dtypes.u64 [198]
200 Ops.REFPARAM dtypes.f16 [1, 199] ParamArg(slot=1, dtype=dtypes.f16)
201 Ops.SHRINK dtypes.f16 [200, 56, 7]
202 Ops.LOAD dtypes.f16 [201]
203 Ops.INDEX dtypes.f16 [202, 43]
204 Ops.INDEX dtypes.u64 [193, 30]
205 Ops.LOAD dtypes.u64 [204]
206 Ops.REFPARAM dtypes.f16 [1, 205] ParamArg(slot=2, dtype=dtypes.f16)
207 Ops.SHRINK dtypes.f16 [206, 62, 30]
208 Ops.LOAD dtypes.f16 [207]
209 Ops.INDEX dtypes.f16 [208, 43]
210 Ops.MUL dtypes.f16 [203, 209]
211 Ops.CAST dtypes.f32 [210] dtypes.f32
212 Ops.INDEX dtypes.f16 [202, 13]
213 Ops.SHRINK dtypes.f16 [206, 71, 30]
214 Ops.LOAD dtypes.f16 [213]
215 Ops.INDEX dtypes.f16 [214, 43]
216 Ops.MUL dtypes.f16 [212, 215]
217 Ops.CAST dtypes.f32 [216] dtypes.f32
218 Ops.ADD dtypes.f32 [211, 217]
219 Ops.INDEX dtypes.f16 [202, 30]
220 Ops.SHRINK dtypes.f16 [206, 81, 30]
221 Ops.LOAD dtypes.f16 [220]
222 Ops.INDEX dtypes.f16 [221, 43]
223 Ops.MUL dtypes.f16 [219, 222]
224 Ops.CAST dtypes.f32 [223] dtypes.f32
225 Ops.ADD dtypes.f32 [218, 224]
226 Ops.INDEX dtypes.f16 [202, 16]
227 Ops.SHRINK dtypes.f16 [206, 91, 30]
228 Ops.LOAD dtypes.f16 [227]
229 Ops.INDEX dtypes.f16 [228, 43]
230 Ops.MUL dtypes.f16 [226, 229]
231 Ops.CAST dtypes.f32 [230] dtypes.f32
232 Ops.ADD dtypes.f32 [225, 231]
233 Ops.SHRINK dtypes.f16 [200, 98, 7]
234 Ops.LOAD dtypes.f16 [233]
235 Ops.INDEX dtypes.f16 [234, 43]
236 Ops.SHRINK dtypes.f16 [206, 104, 30]
237 Ops.LOAD dtypes.f16 [236]
238 Ops.INDEX dtypes.f16 [237, 43]
239 Ops.MUL dtypes.f16 [235, 238]
240 Ops.CAST dtypes.f32 [239] dtypes.f32
241 Ops.ADD dtypes.f32 [232, 240]
242 Ops.INDEX dtypes.f16 [234, 13]
243 Ops.SHRINK dtypes.f16 [206, 114, 30]
244 Ops.LOAD dtypes.f16 [243]
245 Ops.INDEX dtypes.f16 [244, 43]
246 Ops.MUL dtypes.f16 [242, 245]
247 Ops.CAST dtypes.f32 [246] dtypes.f32
248 Ops.ADD dtypes.f32 [241, 247]
249 Ops.INDEX dtypes.f16 [234, 30]
250 Ops.SHRINK dtypes.f16 [206, 124, 30]
251 Ops.LOAD dtypes.f16 [250]
252 Ops.INDEX dtypes.f16 [251, 43]
253 Ops.MUL dtypes.f16 [249, 252]
254 Ops.CAST dtypes.f32 [253] dtypes.f32
255 Ops.ADD dtypes.f32 [248, 254]
256 Ops.INDEX dtypes.f16 [234, 16]
257 Ops.SHRINK dtypes.f16 [206, 134, 30]
258 Ops.LOAD dtypes.f16 [257]
259 Ops.INDEX dtypes.f16 [258, 43]
260 Ops.MUL dtypes.f16 [256, 259]
261 Ops.CAST dtypes.f32 [260] dtypes.f32
262 Ops.ADD dtypes.f32 [255, 261]
263 Ops.ADD dtypes.f32 [53, 262]
264 Ops.STORE dtypes.void [52, 263]
265 Ops.INDEX dtypes.f16 [208, 13]
266 Ops.MUL dtypes.f16 [203, 265]
267 Ops.CAST dtypes.f32 [266] dtypes.f32
268 Ops.INDEX dtypes.f16 [214, 13]
269 Ops.MUL dtypes.f16 [212, 268]
270 Ops.CAST dtypes.f32 [269] dtypes.f32
271 Ops.ADD dtypes.f32 [267, 270]
272 Ops.INDEX dtypes.f16 [221, 13]
273 Ops.MUL dtypes.f16 [219, 272]
274 Ops.CAST dtypes.f32 [273] dtypes.f32
275 Ops.ADD dtypes.f32 [271, 274]
276 Ops.INDEX dtypes.f16 [228, 13]
277 Ops.MUL dtypes.f16 [226, 276]
278 Ops.CAST dtypes.f32 [277] dtypes.f32
279 Ops.ADD dtypes.f32 [275, 278]
280 Ops.INDEX dtypes.f16 [237, 13]
281 Ops.MUL dtypes.f16 [235, 280]
282 Ops.CAST dtypes.f32 [281] dtypes.f32
283 Ops.ADD dtypes.f32 [279, 282]
284 Ops.INDEX dtypes.f16 [244, 13]
285 Ops.MUL dtypes.f16 [242, 284]
286 Ops.CAST dtypes.f32 [285] dtypes.f32
287 Ops.ADD dtypes.f32 [283, 286]
288 Ops.INDEX dtypes.f16 [251, 13]
289 Ops.MUL dtypes.f16 [249, 288]
290 Ops.CAST dtypes.f32 [289] dtypes.f32
291 Ops.ADD dtypes.f32 [287, 290]
292 Ops.INDEX dtypes.f16 [258, 13]
293 Ops.MUL dtypes.f16 [256, 292]
294 Ops.CAST dtypes.f32 [293] dtypes.f32
295 Ops.ADD dtypes.f32 [291, 294]
296 Ops.ADD dtypes.f32 [144, 295]
297 Ops.STORE dtypes.void [143, 296]
298 Ops.AFTER dtypes.void [0, 264, 297]
299 Ops.END dtypes.void [298, 50]
300 Ops.AFTER dtypes.f32 [40, 299]
301 Ops.INDEX dtypes.f32 [300, 43]
302 Ops.LOAD dtypes.f32 [301]
303 Ops.CAST dtypes.f16 [302] dtypes.f16
304 Ops.INDEX dtypes.f32 [300, 13]
305 Ops.LOAD dtypes.f32 [304]
306 Ops.CAST dtypes.f16 [305] dtypes.f16
307 Ops.STACK dtypes.f16 [303, 306]
308 Ops.STORE dtypes.void [197, 307]
309 Ops.AFTER dtypes.void [0, 308]
310 Ops.SINK dtypes.void [309] KernelInfo(name="r_8_8_32_2_8_2_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),), estimates=Estimates(ops=524288, lds=794624, mem=24576), optimized=True)
311 Ops.LINEAR dtypes.void [191, 192, 29, 40, 193, 12, 13, 198, 199, 30, 204, 205, 0, 1, 42, 43, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 37, 41, 44, 45, 46, 48, 200, 206, 69, 70, 79, 80, 89, 90, 102, 103, 112, 113, 122, 123, 132, 133, 47, 49, 50, 51, 52, 53, 55, 56, 201, 202, 61, 62, 207, 208, 71, 213, 214, 81, 220, 221, 91, 227, 228, 98, 233, 234, 104, 236, 237, 114, 243, 244, 124, 250, 251, 134, 257, 258, 143, 144, 203, 209, 210, 211, 212, 215, 216, 217, 218, 219, 222, 223, 224, 225, 226, 229, 230, 231, 232, 235, 238, 239, 240, 241, 242, 245, 246, 247, 248, 249, 252, 253, 254, 255, 256, 259, 260, 261, 262, 263, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 264, 297, 298, 299, 194, 195, 300, 301, 302, 304, 305, 196, 38, 197, 303, 306, 307, 308, 309, 310]
312 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_8_8_32_2_8_2_2_2(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int lidx0 = lid.x; /* 32 */\n  int gidx1 = gid.y; /* 8 */\n  int alu0 = (((lidx0>>4)<<8)+(((lidx0>>1)&3)<<6)+(gidx1<<9));\n  int gidx0 = gid.x; /* 8 */\n  int alu1 = ((((lidx0>>3)&1)<<2)+(gidx0<<3)+((lidx0&1)<<1));\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    int alu4 = (alu0+(Lidx0<<3));\n    half4 val2 = (*((device half4*)((((device half*)(val0))+alu4))));\n    int alu5 = (alu1+(Lidx0<<9));\n    half2 val3 = (*((device half2*)((((device half*)(val1))+alu5))));\n    half2 val4 = (*((device half2*)((((device half*)(val1))+(alu5+64)))));\n    half2 val5 = (*((device half2*)((((device half*)(val1))+(alu5+128)))));\n    half2 val6 = (*((device half2*)((((device half*)(val1))+(alu5+192)))));\n    half4 val7 = (*((device half4*)((((device half*)(val0))+(alu4+4)))));\n    half2 val8 = (*((device half2*)((((device half*)(val1))+(alu5+256)))));\n    half2 val9 = (*((device half2*)((((device half*)(val1))+(alu5+320)))));\n    half2 val10 = (*((device half2*)((((device half*)(val1))+(alu5+384)))));\n    half2 val11 = (*((device half2*)((((device half*)(val1))+(alu5+448)))));\n    *(buf0+0) = ((*(buf0+0))+(((float)((val2.x*val3.x)))+((float)((val2.y*val4.x)))+((float)((val2.z*val5.x)))+((float)((val2.w*val6.x)))+((float)((val7.x*val8.x)))+((float)((val7.y*val9.x)))+((float)((val7.z*val10.x)))+((float)((val7.w*val11.x)))));\n    *(buf0+1) = ((*(buf0+1))+(((float)((val2.x*val3.y)))+((float)((val2.y*val4.y)))+((float)((val2.z*val5.y)))+((float)((val2.w*val6.y)))+((float)((val7.x*val8.y)))+((float)((val7.y*val9.y)))+((float)((val7.z*val10.y)))+((float)((val7.w*val11.y)))));\n  }\n  unsigned long val12 = (*(((device unsigned long*)(args_24))+0));\n  *((device half2*)((((device half*)(val12))+(alu0+alu1)))) = half2(((half)((*(buf0+0)))),((half)((*(buf0+1)))));\n}"
313 Ops.PROGRAM dtypes.void [310, 311, 312] ProgramInfo(global_size=(8, 8, 1), local_size=(32, 1, 1), params=(%2, %54, %60), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
314 Ops.SINK dtypes.void [190, 313]

