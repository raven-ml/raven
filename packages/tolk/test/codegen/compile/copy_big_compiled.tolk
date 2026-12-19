# tolk D80 D141 D151 golden=1dfc3bc99509a6a97b2791174c8dd1b0
0 Ops.CONST dtypes.weakint [] 1048576
1 Ops.PARAM dtypes.u8 [0] ParamArg(slot=0, dtype=dtypes.u8)
2 Ops.PARAM dtypes.u8 [0] ParamArg(slot=1, dtype=dtypes.u8)
3 Ops.STORE dtypes.void [1, 2]
4 Ops.ALLOC dtypes.i8 [0] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU:1")
5 Ops.BITCAST dtypes.u8 [4] dtypes.u8
6 Ops.BUFFER dtypes.u8 [0] ParamArg(slot=1, dtype=dtypes.u8, device="CPU")
7 Ops.CALL dtypes.void [3, 5, 6] CallInfo()
8 Ops.STACK dtypes.void []
9 Ops.CONST dtypes.weakint [] 32
10 Ops.PARAM dtypes.u8 [9] ParamArg(slot=0, dtype=dtypes.u8, name="args")
11 Ops.BITCAST dtypes.u64 [10] dtypes.u64
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.INDEX dtypes.u64 [11, 13]
15 Ops.LOAD dtypes.u64 [14]
16 Ops.REFPARAM dtypes.u8 [0, 15] ParamArg(slot=0, dtype=dtypes.u8)
17 Ops.BITCAST dtypes.i32 [10] dtypes.i32
18 Ops.CONST dtypes.weakint [] 4
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.INDEX dtypes.i32 [17, 19]
21 Ops.LOAD dtypes.i32 [20]
22 Ops.CONST dtypes.weakint [] 5
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.INDEX dtypes.i32 [17, 23]
25 Ops.LOAD dtypes.i32 [24]
26 Ops.SUB dtypes.i32 [25, 21]
27 Ops.RANGE dtypes.i32 [26] (AxisType.WEAK, 0)
28 Ops.ADD dtypes.i32 [21, 27]
29 Ops.CONST dtypes.weakint [] 6
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.SHL dtypes.i32 [28, 30]
32 Ops.CONST dtypes.weakint [] 16
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.SHRINK dtypes.u8 [16, 31, 33]
35 Ops.CONST dtypes.weakint [] 1
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.INDEX dtypes.u64 [11, 36]
38 Ops.LOAD dtypes.u64 [37]
39 Ops.REFPARAM dtypes.u8 [0, 38] ParamArg(slot=1, dtype=dtypes.u8)
40 Ops.SHRINK dtypes.u8 [39, 31, 33]
41 Ops.LOAD dtypes.u8 [40]
42 Ops.INDEX dtypes.u8 [41, 13]
43 Ops.INDEX dtypes.u8 [41, 36]
44 Ops.CONST dtypes.weakint [] 2
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.INDEX dtypes.u8 [41, 45]
47 Ops.CONST dtypes.weakint [] 3
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.INDEX dtypes.u8 [41, 48]
50 Ops.INDEX dtypes.u8 [41, 19]
51 Ops.INDEX dtypes.u8 [41, 23]
52 Ops.INDEX dtypes.u8 [41, 30]
53 Ops.CONST dtypes.weakint [] 7
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.INDEX dtypes.u8 [41, 54]
56 Ops.CONST dtypes.weakint [] 8
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.INDEX dtypes.u8 [41, 57]
59 Ops.CONST dtypes.weakint [] 9
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.INDEX dtypes.u8 [41, 60]
62 Ops.CONST dtypes.weakint [] 10
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.INDEX dtypes.u8 [41, 63]
65 Ops.CONST dtypes.weakint [] 11
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.INDEX dtypes.u8 [41, 66]
68 Ops.CONST dtypes.weakint [] 12
69 Ops.CAST dtypes.i32 [68] dtypes.i32
70 Ops.INDEX dtypes.u8 [41, 69]
71 Ops.CONST dtypes.weakint [] 13
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.INDEX dtypes.u8 [41, 72]
74 Ops.CONST dtypes.weakint [] 14
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.INDEX dtypes.u8 [41, 75]
77 Ops.CONST dtypes.weakint [] 15
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.INDEX dtypes.u8 [41, 78]
80 Ops.ADD dtypes.i32 [31, 33]
81 Ops.SHRINK dtypes.u8 [39, 80, 33]
82 Ops.LOAD dtypes.u8 [81]
83 Ops.INDEX dtypes.u8 [82, 13]
84 Ops.INDEX dtypes.u8 [82, 36]
85 Ops.INDEX dtypes.u8 [82, 45]
86 Ops.INDEX dtypes.u8 [82, 48]
87 Ops.INDEX dtypes.u8 [82, 19]
88 Ops.INDEX dtypes.u8 [82, 23]
89 Ops.INDEX dtypes.u8 [82, 30]
90 Ops.INDEX dtypes.u8 [82, 54]
91 Ops.INDEX dtypes.u8 [82, 57]
92 Ops.INDEX dtypes.u8 [82, 60]
93 Ops.INDEX dtypes.u8 [82, 63]
94 Ops.INDEX dtypes.u8 [82, 66]
95 Ops.INDEX dtypes.u8 [82, 69]
96 Ops.INDEX dtypes.u8 [82, 72]
97 Ops.INDEX dtypes.u8 [82, 75]
98 Ops.INDEX dtypes.u8 [82, 78]
99 Ops.CAST dtypes.i32 [9] dtypes.i32
100 Ops.ADD dtypes.i32 [31, 99]
101 Ops.SHRINK dtypes.u8 [39, 100, 33]
102 Ops.LOAD dtypes.u8 [101]
103 Ops.INDEX dtypes.u8 [102, 13]
104 Ops.INDEX dtypes.u8 [102, 36]
105 Ops.INDEX dtypes.u8 [102, 45]
106 Ops.INDEX dtypes.u8 [102, 48]
107 Ops.INDEX dtypes.u8 [102, 19]
108 Ops.INDEX dtypes.u8 [102, 23]
109 Ops.INDEX dtypes.u8 [102, 30]
110 Ops.INDEX dtypes.u8 [102, 54]
111 Ops.INDEX dtypes.u8 [102, 57]
112 Ops.INDEX dtypes.u8 [102, 60]
113 Ops.INDEX dtypes.u8 [102, 63]
114 Ops.INDEX dtypes.u8 [102, 66]
115 Ops.INDEX dtypes.u8 [102, 69]
116 Ops.INDEX dtypes.u8 [102, 72]
117 Ops.INDEX dtypes.u8 [102, 75]
118 Ops.INDEX dtypes.u8 [102, 78]
119 Ops.CONST dtypes.weakint [] 48
120 Ops.CAST dtypes.i32 [119] dtypes.i32
121 Ops.ADD dtypes.i32 [31, 120]
122 Ops.SHRINK dtypes.u8 [39, 121, 33]
123 Ops.LOAD dtypes.u8 [122]
124 Ops.INDEX dtypes.u8 [123, 13]
125 Ops.INDEX dtypes.u8 [123, 36]
126 Ops.INDEX dtypes.u8 [123, 45]
127 Ops.INDEX dtypes.u8 [123, 48]
128 Ops.INDEX dtypes.u8 [123, 19]
129 Ops.INDEX dtypes.u8 [123, 23]
130 Ops.INDEX dtypes.u8 [123, 30]
131 Ops.INDEX dtypes.u8 [123, 54]
132 Ops.INDEX dtypes.u8 [123, 57]
133 Ops.INDEX dtypes.u8 [123, 60]
134 Ops.INDEX dtypes.u8 [123, 63]
135 Ops.INDEX dtypes.u8 [123, 66]
136 Ops.INDEX dtypes.u8 [123, 69]
137 Ops.INDEX dtypes.u8 [123, 72]
138 Ops.INDEX dtypes.u8 [123, 75]
139 Ops.INDEX dtypes.u8 [123, 78]
140 Ops.STACK dtypes.u8 [42, 43, 46, 49, 50, 51, 52, 55, 58, 61, 64, 67, 70, 73, 76, 79, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139]
141 Ops.CAST dtypes.u32 [140] dtypes.u32
142 Ops.CAST dtypes.u32 [35] dtypes.u32
143 Ops.ADD dtypes.u32 [141, 142]
144 Ops.CAST dtypes.u8 [143] dtypes.u8
145 Ops.INDEX dtypes.u8 [144, 13]
146 Ops.INDEX dtypes.u8 [144, 36]
147 Ops.INDEX dtypes.u8 [144, 45]
148 Ops.INDEX dtypes.u8 [144, 48]
149 Ops.INDEX dtypes.u8 [144, 19]
150 Ops.INDEX dtypes.u8 [144, 23]
151 Ops.INDEX dtypes.u8 [144, 30]
152 Ops.INDEX dtypes.u8 [144, 54]
153 Ops.INDEX dtypes.u8 [144, 57]
154 Ops.INDEX dtypes.u8 [144, 60]
155 Ops.INDEX dtypes.u8 [144, 63]
156 Ops.INDEX dtypes.u8 [144, 66]
157 Ops.INDEX dtypes.u8 [144, 69]
158 Ops.INDEX dtypes.u8 [144, 72]
159 Ops.INDEX dtypes.u8 [144, 75]
160 Ops.INDEX dtypes.u8 [144, 78]
161 Ops.STACK dtypes.u8 [145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160]
162 Ops.STORE dtypes.void [34, 161]
163 Ops.SHRINK dtypes.u8 [16, 80, 33]
164 Ops.INDEX dtypes.u8 [144, 33]
165 Ops.CONST dtypes.weakint [] 17
166 Ops.CAST dtypes.i32 [165] dtypes.i32
167 Ops.INDEX dtypes.u8 [144, 166]
168 Ops.CONST dtypes.weakint [] 18
169 Ops.CAST dtypes.i32 [168] dtypes.i32
170 Ops.INDEX dtypes.u8 [144, 169]
171 Ops.CONST dtypes.weakint [] 19
172 Ops.CAST dtypes.i32 [171] dtypes.i32
173 Ops.INDEX dtypes.u8 [144, 172]
174 Ops.CONST dtypes.weakint [] 20
175 Ops.CAST dtypes.i32 [174] dtypes.i32
176 Ops.INDEX dtypes.u8 [144, 175]
177 Ops.CONST dtypes.weakint [] 21
178 Ops.CAST dtypes.i32 [177] dtypes.i32
179 Ops.INDEX dtypes.u8 [144, 178]
180 Ops.CONST dtypes.weakint [] 22
181 Ops.CAST dtypes.i32 [180] dtypes.i32
182 Ops.INDEX dtypes.u8 [144, 181]
183 Ops.CONST dtypes.weakint [] 23
184 Ops.CAST dtypes.i32 [183] dtypes.i32
185 Ops.INDEX dtypes.u8 [144, 184]
186 Ops.CONST dtypes.weakint [] 24
187 Ops.CAST dtypes.i32 [186] dtypes.i32
188 Ops.INDEX dtypes.u8 [144, 187]
189 Ops.CONST dtypes.weakint [] 25
190 Ops.CAST dtypes.i32 [189] dtypes.i32
191 Ops.INDEX dtypes.u8 [144, 190]
192 Ops.CONST dtypes.weakint [] 26
193 Ops.CAST dtypes.i32 [192] dtypes.i32
194 Ops.INDEX dtypes.u8 [144, 193]
195 Ops.CONST dtypes.weakint [] 27
196 Ops.CAST dtypes.i32 [195] dtypes.i32
197 Ops.INDEX dtypes.u8 [144, 196]
198 Ops.CONST dtypes.weakint [] 28
199 Ops.CAST dtypes.i32 [198] dtypes.i32
200 Ops.INDEX dtypes.u8 [144, 199]
201 Ops.CONST dtypes.weakint [] 29
202 Ops.CAST dtypes.i32 [201] dtypes.i32
203 Ops.INDEX dtypes.u8 [144, 202]
204 Ops.CONST dtypes.weakint [] 30
205 Ops.CAST dtypes.i32 [204] dtypes.i32
206 Ops.INDEX dtypes.u8 [144, 205]
207 Ops.CONST dtypes.weakint [] 31
208 Ops.CAST dtypes.i32 [207] dtypes.i32
209 Ops.INDEX dtypes.u8 [144, 208]
210 Ops.STACK dtypes.u8 [164, 167, 170, 173, 176, 179, 182, 185, 188, 191, 194, 197, 200, 203, 206, 209]
211 Ops.STORE dtypes.void [163, 210]
212 Ops.SHRINK dtypes.u8 [16, 100, 33]
213 Ops.INDEX dtypes.u8 [144, 99]
214 Ops.CONST dtypes.weakint [] 33
215 Ops.CAST dtypes.i32 [214] dtypes.i32
216 Ops.INDEX dtypes.u8 [144, 215]
217 Ops.CONST dtypes.weakint [] 34
218 Ops.CAST dtypes.i32 [217] dtypes.i32
219 Ops.INDEX dtypes.u8 [144, 218]
220 Ops.CONST dtypes.weakint [] 35
221 Ops.CAST dtypes.i32 [220] dtypes.i32
222 Ops.INDEX dtypes.u8 [144, 221]
223 Ops.CONST dtypes.weakint [] 36
224 Ops.CAST dtypes.i32 [223] dtypes.i32
225 Ops.INDEX dtypes.u8 [144, 224]
226 Ops.CONST dtypes.weakint [] 37
227 Ops.CAST dtypes.i32 [226] dtypes.i32
228 Ops.INDEX dtypes.u8 [144, 227]
229 Ops.CONST dtypes.weakint [] 38
230 Ops.CAST dtypes.i32 [229] dtypes.i32
231 Ops.INDEX dtypes.u8 [144, 230]
232 Ops.CONST dtypes.weakint [] 39
233 Ops.CAST dtypes.i32 [232] dtypes.i32
234 Ops.INDEX dtypes.u8 [144, 233]
235 Ops.CONST dtypes.weakint [] 40
236 Ops.CAST dtypes.i32 [235] dtypes.i32
237 Ops.INDEX dtypes.u8 [144, 236]
238 Ops.CONST dtypes.weakint [] 41
239 Ops.CAST dtypes.i32 [238] dtypes.i32
240 Ops.INDEX dtypes.u8 [144, 239]
241 Ops.CONST dtypes.weakint [] 42
242 Ops.CAST dtypes.i32 [241] dtypes.i32
243 Ops.INDEX dtypes.u8 [144, 242]
244 Ops.CONST dtypes.weakint [] 43
245 Ops.CAST dtypes.i32 [244] dtypes.i32
246 Ops.INDEX dtypes.u8 [144, 245]
247 Ops.CONST dtypes.weakint [] 44
248 Ops.CAST dtypes.i32 [247] dtypes.i32
249 Ops.INDEX dtypes.u8 [144, 248]
250 Ops.CONST dtypes.weakint [] 45
251 Ops.CAST dtypes.i32 [250] dtypes.i32
252 Ops.INDEX dtypes.u8 [144, 251]
253 Ops.CONST dtypes.weakint [] 46
254 Ops.CAST dtypes.i32 [253] dtypes.i32
255 Ops.INDEX dtypes.u8 [144, 254]
256 Ops.CONST dtypes.weakint [] 47
257 Ops.CAST dtypes.i32 [256] dtypes.i32
258 Ops.INDEX dtypes.u8 [144, 257]
259 Ops.STACK dtypes.u8 [213, 216, 219, 222, 225, 228, 231, 234, 237, 240, 243, 246, 249, 252, 255, 258]
260 Ops.STORE dtypes.void [212, 259]
261 Ops.SHRINK dtypes.u8 [16, 121, 33]
262 Ops.INDEX dtypes.u8 [144, 120]
263 Ops.CONST dtypes.weakint [] 49
264 Ops.CAST dtypes.i32 [263] dtypes.i32
265 Ops.INDEX dtypes.u8 [144, 264]
266 Ops.CONST dtypes.weakint [] 50
267 Ops.CAST dtypes.i32 [266] dtypes.i32
268 Ops.INDEX dtypes.u8 [144, 267]
269 Ops.CONST dtypes.weakint [] 51
270 Ops.CAST dtypes.i32 [269] dtypes.i32
271 Ops.INDEX dtypes.u8 [144, 270]
272 Ops.CONST dtypes.weakint [] 52
273 Ops.CAST dtypes.i32 [272] dtypes.i32
274 Ops.INDEX dtypes.u8 [144, 273]
275 Ops.CONST dtypes.weakint [] 53
276 Ops.CAST dtypes.i32 [275] dtypes.i32
277 Ops.INDEX dtypes.u8 [144, 276]
278 Ops.CONST dtypes.weakint [] 54
279 Ops.CAST dtypes.i32 [278] dtypes.i32
280 Ops.INDEX dtypes.u8 [144, 279]
281 Ops.CONST dtypes.weakint [] 55
282 Ops.CAST dtypes.i32 [281] dtypes.i32
283 Ops.INDEX dtypes.u8 [144, 282]
284 Ops.CONST dtypes.weakint [] 56
285 Ops.CAST dtypes.i32 [284] dtypes.i32
286 Ops.INDEX dtypes.u8 [144, 285]
287 Ops.CONST dtypes.weakint [] 57
288 Ops.CAST dtypes.i32 [287] dtypes.i32
289 Ops.INDEX dtypes.u8 [144, 288]
290 Ops.CONST dtypes.weakint [] 58
291 Ops.CAST dtypes.i32 [290] dtypes.i32
292 Ops.INDEX dtypes.u8 [144, 291]
293 Ops.CONST dtypes.weakint [] 59
294 Ops.CAST dtypes.i32 [293] dtypes.i32
295 Ops.INDEX dtypes.u8 [144, 294]
296 Ops.CONST dtypes.weakint [] 60
297 Ops.CAST dtypes.i32 [296] dtypes.i32
298 Ops.INDEX dtypes.u8 [144, 297]
299 Ops.CONST dtypes.weakint [] 61
300 Ops.CAST dtypes.i32 [299] dtypes.i32
301 Ops.INDEX dtypes.u8 [144, 300]
302 Ops.CONST dtypes.weakint [] 62
303 Ops.CAST dtypes.i32 [302] dtypes.i32
304 Ops.INDEX dtypes.u8 [144, 303]
305 Ops.CONST dtypes.weakint [] 63
306 Ops.CAST dtypes.i32 [305] dtypes.i32
307 Ops.INDEX dtypes.u8 [144, 306]
308 Ops.STACK dtypes.u8 [262, 265, 268, 271, 274, 277, 280, 283, 286, 289, 292, 295, 298, 301, 304, 307]
309 Ops.STORE dtypes.void [261, 308]
310 Ops.AFTER dtypes.void [8, 162, 211, 260, 309]
311 Ops.END dtypes.void [310, 27]
312 Ops.SINK dtypes.void [311] KernelInfo(name="E_16384_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=1048576, lds=2097152, mem=2097152), optimized=True, split=(16384, 2, 3))
313 Ops.LINEAR dtypes.void [9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 35, 36, 37, 38, 8, 0, 16, 26, 29, 30, 32, 33, 39, 44, 45, 47, 48, 53, 54, 56, 57, 59, 60, 62, 63, 65, 66, 68, 69, 71, 72, 74, 75, 77, 78, 99, 119, 120, 142, 165, 166, 168, 169, 171, 172, 174, 175, 177, 178, 180, 181, 183, 184, 186, 187, 189, 190, 192, 193, 195, 196, 198, 199, 201, 202, 204, 205, 207, 208, 214, 215, 217, 218, 220, 221, 223, 224, 226, 227, 229, 230, 232, 233, 235, 236, 238, 239, 241, 242, 244, 245, 247, 248, 250, 251, 253, 254, 256, 257, 263, 264, 266, 267, 269, 270, 272, 273, 275, 276, 278, 279, 281, 282, 284, 285, 287, 288, 290, 291, 293, 294, 296, 297, 299, 300, 302, 303, 305, 306, 27, 28, 31, 40, 41, 80, 81, 82, 100, 101, 102, 121, 122, 123, 34, 42, 43, 46, 49, 50, 51, 52, 55, 58, 61, 64, 67, 70, 73, 76, 79, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 163, 164, 167, 170, 173, 176, 179, 182, 185, 188, 191, 194, 197, 200, 203, 206, 209, 210, 212, 213, 216, 219, 222, 225, 228, 231, 234, 237, 240, 243, 246, 249, 252, 255, 258, 259, 261, 262, 265, 268, 271, 274, 277, 280, 283, 286, 289, 292, 295, 298, 301, 304, 307, 308, 162, 211, 260, 309, 310, 311, 312]
314 Ops.SOURCE dtypes.void [] "typedef unsigned char unsigned_char16 __attribute__((aligned(1),ext_vector_type(16)));\ntypedef unsigned char unsigned_char64 __attribute__((aligned(1),ext_vector_type(64)));\ntypedef unsigned int unsigned_int64 __attribute__((aligned(4),ext_vector_type(64)));\n__attribute__((min_vector_width(512))) void E_16384_16_4(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<6);\n    unsigned_char16 val4 = (*((unsigned_char16*)((((unsigned char*)(val3))+alu0))));\n    int alu1 = (alu0+16);\n    unsigned_char16 val5 = (*((unsigned_char16*)((((unsigned char*)(val3))+alu1))));\n    int alu2 = (alu0+32);\n    unsigned_char16 val6 = (*((unsigned_char16*)((((unsigned char*)(val3))+alu2))));\n    int alu3 = (alu0+48);\n    unsigned_char16 val7 = (*((unsigned_char16*)((((unsigned char*)(val3))+alu3))));\n    unsigned_int64 cast0 = __builtin_convertvector((unsigned_char64){val4[0],val4[1],val4[2],val4[3],val4[4],val4[5],val4[6],val4[7],val4[8],val4[9],val4[10],val4[11],val4[12],val4[13],val4[14],val4[15],val5[0],val5[1],val5[2],val5[3],val5[4],val5[5],val5[6],val5[7],val5[8],val5[9],val5[10],val5[11],val5[12],val5[13],val5[14],val5[15],val6[0],val6[1],val6[2],val6[3],val6[4],val6[5],val6[6],val6[7],val6[8],val6[9],val6[10],val6[11],val6[12],val6[13],val6[14],val6[15],val7[0],val7[1],val7[2],val7[3],val7[4],val7[5],val7[6],val7[7],val7[8],val7[9],val7[10],val7[11],val7[12],val7[13],val7[14],val7[15]}, unsigned_int64);\n    unsigned_char64 cast1 = __builtin_convertvector((cast0+1u), unsigned_char64);\n    *((unsigned_char16*)((((unsigned char*)(val0))+alu0))) = ((unsigned_char16)__builtin_shufflevector(cast1, cast1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));\n    *((unsigned_char16*)((((unsigned char*)(val0))+alu1))) = ((unsigned_char16)__builtin_shufflevector(cast1, cast1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31));\n    *((unsigned_char16*)((((unsigned char*)(val0))+alu2))) = ((unsigned_char16)__builtin_shufflevector(cast1, cast1, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47));\n    *((unsigned_char16*)((((unsigned char*)(val0))+alu3))) = ((unsigned_char16)__builtin_shufflevector(cast1, cast1, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63));\n  }\n}\n"
315 Ops.BINARY dtypes.u8 [] b"typedef unsigned char unsigned_char16 __attribute__((aligned(1),ext_vector_type(16)));\ntypedef unsigned char unsigned_char64 __attribute__((aligned(1),ext_vector_type(64)));\ntypedef unsigned int unsigned_int64 __attribute__((aligned(4),ext_vector_type(64)));\n__attribute__((min_vector_width(512))) void E_16384_16_4(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<6);\n    unsigned_char16 val4 = (*((unsigned_char16*)((((unsigned char*)(val3))+alu0))));\n    int alu1 = (alu0+16);\n    unsigned_char16 val5 = (*((unsigned_char16*)((((unsigned char*)(val3))+alu1))));\n    int alu2 = (alu0+32);\n    unsigned_char16 val6 = (*((unsigned_char16*)((((unsigned char*)(val3))+alu2))));\n    int alu3 = (alu0+48);\n    unsigned_char16 val7 = (*((unsigned_char16*)((((unsigned char*)(val3))+alu3))));\n    unsigned_int64 cast0 = __builtin_convertvector((unsigned_char64){val4[0],val4[1],val4[2],val4[3],val4[4],val4[5],val4[6],val4[7],val4[8],val4[9],val4[10],val4[11],val4[12],val4[13],val4[14],val4[15],val5[0],val5[1],val5[2],val5[3],val5[4],val5[5],val5[6],val5[7],val5[8],val5[9],val5[10],val5[11],val5[12],val5[13],val5[14],val5[15],val6[0],val6[1],val6[2],val6[3],val6[4],val6[5],val6[6],val6[7],val6[8],val6[9],val6[10],val6[11],val6[12],val6[13],val6[14],val6[15],val7[0],val7[1],val7[2],val7[3],val7[4],val7[5],val7[6],val7[7],val7[8],val7[9],val7[10],val7[11],val7[12],val7[13],val7[14],val7[15]}, unsigned_int64);\n    unsigned_char64 cast1 = __builtin_convertvector((cast0+1u), unsigned_char64);\n    *((unsigned_char16*)((((unsigned char*)(val0))+alu0))) = ((unsigned_char16)__builtin_shufflevector(cast1, cast1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));\n    *((unsigned_char16*)((((unsigned char*)(val0))+alu1))) = ((unsigned_char16)__builtin_shufflevector(cast1, cast1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31));\n    *((unsigned_char16*)((((unsigned char*)(val0))+alu2))) = ((unsigned_char16)__builtin_shufflevector(cast1, cast1, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47));\n    *((unsigned_char16*)((((unsigned char*)(val0))+alu3))) = ((unsigned_char16)__builtin_shufflevector(cast1, cast1, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63));\n  }\n}\n"
316 Ops.PARAM dtypes.i32 [8] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 16384), name="block_lo", addrspace=AddrSpace.ALU)
317 Ops.PARAM dtypes.i32 [8] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 16384), name="block_hi", addrspace=AddrSpace.ALU)
318 Ops.PROGRAM dtypes.void [312, 313, 314, 315] ProgramInfo(global_size=(16384, 1, 1), params=(%1, %2, %316, %317), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
319 Ops.BUFFER dtypes.u8 [0] ParamArg(slot=2, dtype=dtypes.u8, device="CPU:1")
320 Ops.CALL dtypes.void [318, 319, 5] CallInfo()
321 Ops.LINEAR dtypes.void [7, 320]

