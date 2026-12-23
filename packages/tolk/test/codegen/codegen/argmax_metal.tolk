# tolk D89 D342 D735 golden=772f2fe776d2b89f33f0bc4c161b228d
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.i32 [1, 3]
5 Ops.CONST dtypes.weakint [] 16
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.CONST dtypes.weakint [] 512
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [3, 10]
12 Ops.SHRINK dtypes.f32 [8, 11, 10]
13 Ops.LOAD dtypes.f32 [12]
14 Ops.CONST dtypes.weakint [] 0
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.f32 [13, 15]
17 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
18 Ops.INDEX dtypes.f32 [17, 3]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.CMPEQ dtypes.bool [16, 19]
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [21, 10]
23 Ops.CONST dtypes.weakint [] 1
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.f32 [13, 24]
26 Ops.CMPEQ dtypes.bool [25, 19]
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.CONST dtypes.weakint [] 15
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.MUL dtypes.i32 [27, 29]
31 Ops.CMPLT dtypes.bool [22, 30]
32 Ops.WHERE dtypes.i32 [31, 30, 22]
33 Ops.CONST dtypes.weakint [] 2
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.INDEX dtypes.f32 [13, 34]
36 Ops.CMPEQ dtypes.bool [35, 19]
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.CONST dtypes.weakint [] 14
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.MUL dtypes.i32 [37, 39]
41 Ops.CMPLT dtypes.bool [32, 40]
42 Ops.WHERE dtypes.i32 [41, 40, 32]
43 Ops.CONST dtypes.weakint [] 3
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.INDEX dtypes.f32 [13, 44]
46 Ops.CMPEQ dtypes.bool [45, 19]
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.CONST dtypes.weakint [] 13
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.MUL dtypes.i32 [47, 49]
51 Ops.CMPLT dtypes.bool [42, 50]
52 Ops.WHERE dtypes.i32 [51, 50, 42]
53 Ops.ADD dtypes.i32 [11, 10]
54 Ops.SHRINK dtypes.f32 [8, 53, 10]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.INDEX dtypes.f32 [55, 15]
57 Ops.CMPEQ dtypes.bool [56, 19]
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.CONST dtypes.weakint [] 12
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.MUL dtypes.i32 [58, 60]
62 Ops.CMPLT dtypes.bool [52, 61]
63 Ops.WHERE dtypes.i32 [62, 61, 52]
64 Ops.INDEX dtypes.f32 [55, 24]
65 Ops.CMPEQ dtypes.bool [64, 19]
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.CONST dtypes.weakint [] 11
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.MUL dtypes.i32 [66, 68]
70 Ops.CMPLT dtypes.bool [63, 69]
71 Ops.WHERE dtypes.i32 [70, 69, 63]
72 Ops.INDEX dtypes.f32 [55, 34]
73 Ops.CMPEQ dtypes.bool [72, 19]
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.CONST dtypes.weakint [] 10
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.MUL dtypes.i32 [74, 76]
78 Ops.CMPLT dtypes.bool [71, 77]
79 Ops.WHERE dtypes.i32 [78, 77, 71]
80 Ops.INDEX dtypes.f32 [55, 44]
81 Ops.CMPEQ dtypes.bool [80, 19]
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.CONST dtypes.weakint [] 9
84 Ops.CAST dtypes.i32 [83] dtypes.i32
85 Ops.MUL dtypes.i32 [82, 84]
86 Ops.CMPLT dtypes.bool [79, 85]
87 Ops.WHERE dtypes.i32 [86, 85, 79]
88 Ops.CONST dtypes.weakint [] 8
89 Ops.CAST dtypes.i32 [88] dtypes.i32
90 Ops.ADD dtypes.i32 [11, 89]
91 Ops.SHRINK dtypes.f32 [8, 90, 10]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.INDEX dtypes.f32 [92, 15]
94 Ops.CMPEQ dtypes.bool [93, 19]
95 Ops.CAST dtypes.i32 [94] dtypes.i32
96 Ops.SHL dtypes.i32 [95, 44]
97 Ops.CMPLT dtypes.bool [87, 96]
98 Ops.WHERE dtypes.i32 [97, 96, 87]
99 Ops.INDEX dtypes.f32 [92, 24]
100 Ops.CMPEQ dtypes.bool [99, 19]
101 Ops.CAST dtypes.i32 [100] dtypes.i32
102 Ops.CONST dtypes.weakint [] 7
103 Ops.CAST dtypes.i32 [102] dtypes.i32
104 Ops.MUL dtypes.i32 [101, 103]
105 Ops.CMPLT dtypes.bool [98, 104]
106 Ops.WHERE dtypes.i32 [105, 104, 98]
107 Ops.INDEX dtypes.f32 [92, 34]
108 Ops.CMPEQ dtypes.bool [107, 19]
109 Ops.CAST dtypes.i32 [108] dtypes.i32
110 Ops.CONST dtypes.weakint [] 6
111 Ops.CAST dtypes.i32 [110] dtypes.i32
112 Ops.MUL dtypes.i32 [109, 111]
113 Ops.CMPLT dtypes.bool [106, 112]
114 Ops.WHERE dtypes.i32 [113, 112, 106]
115 Ops.INDEX dtypes.f32 [92, 44]
116 Ops.CMPEQ dtypes.bool [115, 19]
117 Ops.CAST dtypes.i32 [116] dtypes.i32
118 Ops.CONST dtypes.weakint [] 5
119 Ops.CAST dtypes.i32 [118] dtypes.i32
120 Ops.MUL dtypes.i32 [117, 119]
121 Ops.CMPLT dtypes.bool [114, 120]
122 Ops.WHERE dtypes.i32 [121, 120, 114]
123 Ops.ADD dtypes.i32 [11, 60]
124 Ops.SHRINK dtypes.f32 [8, 123, 10]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.INDEX dtypes.f32 [125, 15]
127 Ops.CMPEQ dtypes.bool [126, 19]
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.SHL dtypes.i32 [128, 34]
130 Ops.CMPLT dtypes.bool [122, 129]
131 Ops.WHERE dtypes.i32 [130, 129, 122]
132 Ops.INDEX dtypes.f32 [125, 24]
133 Ops.CMPEQ dtypes.bool [132, 19]
134 Ops.CAST dtypes.i32 [133] dtypes.i32
135 Ops.MUL dtypes.i32 [134, 44]
136 Ops.CMPLT dtypes.bool [131, 135]
137 Ops.WHERE dtypes.i32 [136, 135, 131]
138 Ops.INDEX dtypes.f32 [125, 34]
139 Ops.CMPEQ dtypes.bool [138, 19]
140 Ops.CAST dtypes.i32 [139] dtypes.i32
141 Ops.SHL dtypes.i32 [140, 24]
142 Ops.CMPLT dtypes.bool [137, 141]
143 Ops.WHERE dtypes.i32 [142, 141, 137]
144 Ops.INDEX dtypes.f32 [125, 44]
145 Ops.CMPEQ dtypes.bool [144, 19]
146 Ops.CAST dtypes.i32 [145] dtypes.i32
147 Ops.CMPLT dtypes.bool [143, 146]
148 Ops.WHERE dtypes.i32 [147, 146, 143]
149 Ops.SUB dtypes.i32 [6, 148]
150 Ops.STORE dtypes.void [4, 149]
151 Ops.SINK dtypes.void [150] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
152 Ops.CONST dtypes.weakint [] 24
153 Ops.PARAM dtypes.u8 [152] ParamArg(slot=0, dtype=dtypes.u8, name="args")
154 Ops.BITCAST dtypes.u64 [153] dtypes.u64
155 Ops.INDEX dtypes.u64 [154, 15]
156 Ops.LOAD dtypes.u64 [155]
157 Ops.REFPARAM dtypes.i32 [0, 156] ParamArg(slot=0, dtype=dtypes.i32)
158 Ops.INDEX dtypes.i32 [157, 3]
159 Ops.INDEX dtypes.u64 [154, 24]
160 Ops.LOAD dtypes.u64 [159]
161 Ops.REFPARAM dtypes.f32 [7, 160] ParamArg(slot=1, dtype=dtypes.f32)
162 Ops.SHRINK dtypes.f32 [161, 11, 10]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.INDEX dtypes.f32 [163, 15]
165 Ops.INDEX dtypes.u64 [154, 34]
166 Ops.LOAD dtypes.u64 [165]
167 Ops.REFPARAM dtypes.f32 [0, 166] ParamArg(slot=2, dtype=dtypes.f32)
168 Ops.INDEX dtypes.f32 [167, 3]
169 Ops.LOAD dtypes.f32 [168]
170 Ops.CMPEQ dtypes.bool [164, 169]
171 Ops.CAST dtypes.i32 [170] dtypes.i32
172 Ops.SHL dtypes.i32 [171, 10]
173 Ops.INDEX dtypes.f32 [163, 24]
174 Ops.CMPEQ dtypes.bool [173, 169]
175 Ops.CAST dtypes.i32 [174] dtypes.i32
176 Ops.MUL dtypes.i32 [175, 29]
177 Ops.CMPLT dtypes.bool [172, 176]
178 Ops.WHERE dtypes.i32 [177, 176, 172]
179 Ops.INDEX dtypes.f32 [163, 34]
180 Ops.CMPEQ dtypes.bool [179, 169]
181 Ops.CAST dtypes.i32 [180] dtypes.i32
182 Ops.MUL dtypes.i32 [181, 39]
183 Ops.CMPLT dtypes.bool [178, 182]
184 Ops.WHERE dtypes.i32 [183, 182, 178]
185 Ops.INDEX dtypes.f32 [163, 44]
186 Ops.CMPEQ dtypes.bool [185, 169]
187 Ops.CAST dtypes.i32 [186] dtypes.i32
188 Ops.MUL dtypes.i32 [187, 49]
189 Ops.CMPLT dtypes.bool [184, 188]
190 Ops.WHERE dtypes.i32 [189, 188, 184]
191 Ops.SHRINK dtypes.f32 [161, 53, 10]
192 Ops.LOAD dtypes.f32 [191]
193 Ops.INDEX dtypes.f32 [192, 15]
194 Ops.CMPEQ dtypes.bool [193, 169]
195 Ops.CAST dtypes.i32 [194] dtypes.i32
196 Ops.MUL dtypes.i32 [195, 60]
197 Ops.CMPLT dtypes.bool [190, 196]
198 Ops.WHERE dtypes.i32 [197, 196, 190]
199 Ops.INDEX dtypes.f32 [192, 24]
200 Ops.CMPEQ dtypes.bool [199, 169]
201 Ops.CAST dtypes.i32 [200] dtypes.i32
202 Ops.MUL dtypes.i32 [201, 68]
203 Ops.CMPLT dtypes.bool [198, 202]
204 Ops.WHERE dtypes.i32 [203, 202, 198]
205 Ops.INDEX dtypes.f32 [192, 34]
206 Ops.CMPEQ dtypes.bool [205, 169]
207 Ops.CAST dtypes.i32 [206] dtypes.i32
208 Ops.MUL dtypes.i32 [207, 76]
209 Ops.CMPLT dtypes.bool [204, 208]
210 Ops.WHERE dtypes.i32 [209, 208, 204]
211 Ops.INDEX dtypes.f32 [192, 44]
212 Ops.CMPEQ dtypes.bool [211, 169]
213 Ops.CAST dtypes.i32 [212] dtypes.i32
214 Ops.MUL dtypes.i32 [213, 84]
215 Ops.CMPLT dtypes.bool [210, 214]
216 Ops.WHERE dtypes.i32 [215, 214, 210]
217 Ops.SHRINK dtypes.f32 [161, 90, 10]
218 Ops.LOAD dtypes.f32 [217]
219 Ops.INDEX dtypes.f32 [218, 15]
220 Ops.CMPEQ dtypes.bool [219, 169]
221 Ops.CAST dtypes.i32 [220] dtypes.i32
222 Ops.SHL dtypes.i32 [221, 44]
223 Ops.CMPLT dtypes.bool [216, 222]
224 Ops.WHERE dtypes.i32 [223, 222, 216]
225 Ops.INDEX dtypes.f32 [218, 24]
226 Ops.CMPEQ dtypes.bool [225, 169]
227 Ops.CAST dtypes.i32 [226] dtypes.i32
228 Ops.MUL dtypes.i32 [227, 103]
229 Ops.CMPLT dtypes.bool [224, 228]
230 Ops.WHERE dtypes.i32 [229, 228, 224]
231 Ops.INDEX dtypes.f32 [218, 34]
232 Ops.CMPEQ dtypes.bool [231, 169]
233 Ops.CAST dtypes.i32 [232] dtypes.i32
234 Ops.MUL dtypes.i32 [233, 111]
235 Ops.CMPLT dtypes.bool [230, 234]
236 Ops.WHERE dtypes.i32 [235, 234, 230]
237 Ops.INDEX dtypes.f32 [218, 44]
238 Ops.CMPEQ dtypes.bool [237, 169]
239 Ops.CAST dtypes.i32 [238] dtypes.i32
240 Ops.MUL dtypes.i32 [239, 119]
241 Ops.CMPLT dtypes.bool [236, 240]
242 Ops.WHERE dtypes.i32 [241, 240, 236]
243 Ops.SHRINK dtypes.f32 [161, 123, 10]
244 Ops.LOAD dtypes.f32 [243]
245 Ops.INDEX dtypes.f32 [244, 15]
246 Ops.CMPEQ dtypes.bool [245, 169]
247 Ops.CAST dtypes.i32 [246] dtypes.i32
248 Ops.SHL dtypes.i32 [247, 34]
249 Ops.CMPLT dtypes.bool [242, 248]
250 Ops.WHERE dtypes.i32 [249, 248, 242]
251 Ops.INDEX dtypes.f32 [244, 24]
252 Ops.CMPEQ dtypes.bool [251, 169]
253 Ops.CAST dtypes.i32 [252] dtypes.i32
254 Ops.MUL dtypes.i32 [253, 44]
255 Ops.CMPLT dtypes.bool [250, 254]
256 Ops.WHERE dtypes.i32 [255, 254, 250]
257 Ops.INDEX dtypes.f32 [244, 34]
258 Ops.CMPEQ dtypes.bool [257, 169]
259 Ops.CAST dtypes.i32 [258] dtypes.i32
260 Ops.SHL dtypes.i32 [259, 24]
261 Ops.CMPLT dtypes.bool [256, 260]
262 Ops.WHERE dtypes.i32 [261, 260, 256]
263 Ops.INDEX dtypes.f32 [244, 44]
264 Ops.CMPEQ dtypes.bool [263, 169]
265 Ops.CAST dtypes.i32 [264] dtypes.i32
266 Ops.CMPLT dtypes.bool [262, 265]
267 Ops.WHERE dtypes.i32 [266, 265, 262]
268 Ops.SUB dtypes.i32 [6, 267]
269 Ops.STORE dtypes.void [158, 268]
270 Ops.SINK dtypes.void [269] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=1984, lds=2304, mem=2304), optimized=True)
271 Ops.LINEAR dtypes.void [152, 153, 154, 14, 15, 155, 156, 23, 24, 159, 160, 0, 2, 3, 7, 161, 9, 10, 11, 162, 163, 33, 34, 165, 166, 167, 168, 169, 53, 191, 192, 88, 89, 90, 217, 218, 59, 60, 123, 243, 244, 157, 158, 5, 6, 164, 170, 171, 172, 173, 174, 175, 28, 29, 176, 177, 178, 179, 180, 181, 38, 39, 182, 183, 184, 43, 44, 185, 186, 187, 48, 49, 188, 189, 190, 193, 194, 195, 196, 197, 198, 199, 200, 201, 67, 68, 202, 203, 204, 205, 206, 207, 75, 76, 208, 209, 210, 211, 212, 213, 83, 84, 214, 215, 216, 219, 220, 221, 222, 223, 224, 225, 226, 227, 102, 103, 228, 229, 230, 231, 232, 233, 110, 111, 234, 235, 236, 237, 238, 239, 118, 119, 240, 241, 242, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270]
272 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_32_16(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  int gidx0 = gid.x; /* 32 */\n  int alu0 = (gidx0<<4);\n  float4 val2 = (*((device float4*)((((device float*)(val1))+alu0))));\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+2));\n  float val4 = (*(((device float*)(val3))+gidx0));\n  float4 val5 = (*((device float4*)((((device float*)(val1))+(alu0+4)))));\n  float4 val6 = (*((device float4*)((((device float*)(val1))+(alu0+8)))));\n  float4 val7 = (*((device float4*)((((device float*)(val1))+(alu0+12)))));\n  int alu1 = (((int)((val2.x==val4)))<<4);\n  int alu2 = (((int)((val2.y==val4)))*15);\n  int alu3 = ((alu1<alu2)?alu2:alu1);\n  int alu4 = (((int)((val2.z==val4)))*14);\n  int alu5 = ((alu3<alu4)?alu4:alu3);\n  int alu6 = (((int)((val2.w==val4)))*13);\n  int alu7 = ((alu5<alu6)?alu6:alu5);\n  int alu8 = (((int)((val5.x==val4)))*12);\n  int alu9 = ((alu7<alu8)?alu8:alu7);\n  int alu10 = (((int)((val5.y==val4)))*11);\n  int alu11 = ((alu9<alu10)?alu10:alu9);\n  int alu12 = (((int)((val5.z==val4)))*10);\n  int alu13 = ((alu11<alu12)?alu12:alu11);\n  int alu14 = (((int)((val5.w==val4)))*9);\n  int alu15 = ((alu13<alu14)?alu14:alu13);\n  int alu16 = (((int)((val6.x==val4)))<<3);\n  int alu17 = ((alu15<alu16)?alu16:alu15);\n  int alu18 = (((int)((val6.y==val4)))*7);\n  int alu19 = ((alu17<alu18)?alu18:alu17);\n  int alu20 = (((int)((val6.z==val4)))*6);\n  int alu21 = ((alu19<alu20)?alu20:alu19);\n  int alu22 = (((int)((val6.w==val4)))*5);\n  int alu23 = ((alu21<alu22)?alu22:alu21);\n  int alu24 = (((int)((val7.x==val4)))<<2);\n  int alu25 = ((alu23<alu24)?alu24:alu23);\n  int alu26 = (((int)((val7.y==val4)))*3);\n  int alu27 = ((alu25<alu26)?alu26:alu25);\n  int alu28 = (((int)((val7.z==val4)))<<1);\n  int alu29 = ((alu27<alu28)?alu28:alu27);\n  int cast0 = ((int)((val7.w==val4)));\n  int alu30 = ((alu29<cast0)?cast0:alu29);\n  *(((device int*)(val0))+gidx0) = (16-alu30);\n}"
273 Ops.PROGRAM dtypes.void [270, 271, 272] ProgramInfo(global_size=(32, 1, 1), params=(%1, %8, %17), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
274 Ops.SINK dtypes.void [151, 273]

