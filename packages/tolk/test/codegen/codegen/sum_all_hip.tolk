# tolk D89 D487 D563 D735 golden=85eae056a8104cda0529514b47f099b4
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 32
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
10 Ops.CMPEQ dtypes.bool [4, 7]
11 Ops.CAST dtypes.i32 [0] dtypes.i32
12 Ops.WHERE dtypes.i32 [10, 11, 7]
13 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
14 Ops.INDEX dtypes.f32 [13, 4]
15 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
16 Ops.AFTER dtypes.f32 [15, 4]
17 Ops.INDEX dtypes.f32 [16, 7]
18 Ops.CONST dtypes.weakfloat [] 0.0
19 Ops.CAST dtypes.f32 [18] dtypes.f32
20 Ops.STORE dtypes.void [17, 19]
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.RANGE dtypes.i32 [22] (AxisType.WEAK, 0)
24 Ops.AFTER dtypes.f32 [15, 20, 23]
25 Ops.INDEX dtypes.f32 [24, 7]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.CONST dtypes.weakint [] 4096
28 Ops.PARAM dtypes.f32 [27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.CONST dtypes.weakint [] 10
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.SHL dtypes.i32 [23, 30]
32 Ops.ADD dtypes.i32 [31, 4]
33 Ops.INDEX dtypes.f32 [28, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.ADD dtypes.i32 [32, 3]
36 Ops.INDEX dtypes.f32 [28, 35]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.ADD dtypes.f32 [34, 37]
39 Ops.CONST dtypes.weakint [] 64
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [32, 40]
42 Ops.INDEX dtypes.f32 [28, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.ADD dtypes.f32 [38, 43]
45 Ops.CONST dtypes.weakint [] 96
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.ADD dtypes.i32 [32, 46]
48 Ops.INDEX dtypes.f32 [28, 47]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.ADD dtypes.f32 [44, 49]
51 Ops.CONST dtypes.weakint [] 128
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.ADD dtypes.i32 [32, 52]
54 Ops.INDEX dtypes.f32 [28, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.ADD dtypes.f32 [50, 55]
57 Ops.CONST dtypes.weakint [] 160
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.ADD dtypes.i32 [32, 58]
60 Ops.INDEX dtypes.f32 [28, 59]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.ADD dtypes.f32 [56, 61]
63 Ops.CONST dtypes.weakint [] 192
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.ADD dtypes.i32 [32, 64]
66 Ops.INDEX dtypes.f32 [28, 65]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.ADD dtypes.f32 [62, 67]
69 Ops.CONST dtypes.weakint [] 224
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.ADD dtypes.i32 [32, 70]
72 Ops.INDEX dtypes.f32 [28, 71]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.ADD dtypes.f32 [68, 73]
75 Ops.CONST dtypes.weakint [] 256
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.ADD dtypes.i32 [32, 76]
78 Ops.INDEX dtypes.f32 [28, 77]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.ADD dtypes.f32 [74, 79]
81 Ops.CONST dtypes.weakint [] 288
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.ADD dtypes.i32 [32, 82]
84 Ops.INDEX dtypes.f32 [28, 83]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.ADD dtypes.f32 [80, 85]
87 Ops.CONST dtypes.weakint [] 320
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.ADD dtypes.i32 [32, 88]
90 Ops.INDEX dtypes.f32 [28, 89]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.ADD dtypes.f32 [86, 91]
93 Ops.CONST dtypes.weakint [] 352
94 Ops.CAST dtypes.i32 [93] dtypes.i32
95 Ops.ADD dtypes.i32 [32, 94]
96 Ops.INDEX dtypes.f32 [28, 95]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.ADD dtypes.f32 [92, 97]
99 Ops.CONST dtypes.weakint [] 384
100 Ops.CAST dtypes.i32 [99] dtypes.i32
101 Ops.ADD dtypes.i32 [32, 100]
102 Ops.INDEX dtypes.f32 [28, 101]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.ADD dtypes.f32 [98, 103]
105 Ops.CONST dtypes.weakint [] 416
106 Ops.CAST dtypes.i32 [105] dtypes.i32
107 Ops.ADD dtypes.i32 [32, 106]
108 Ops.INDEX dtypes.f32 [28, 107]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.ADD dtypes.f32 [104, 109]
111 Ops.CONST dtypes.weakint [] 448
112 Ops.CAST dtypes.i32 [111] dtypes.i32
113 Ops.ADD dtypes.i32 [32, 112]
114 Ops.INDEX dtypes.f32 [28, 113]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.ADD dtypes.f32 [110, 115]
117 Ops.CONST dtypes.weakint [] 480
118 Ops.CAST dtypes.i32 [117] dtypes.i32
119 Ops.ADD dtypes.i32 [32, 118]
120 Ops.INDEX dtypes.f32 [28, 119]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.ADD dtypes.f32 [116, 121]
123 Ops.CONST dtypes.weakint [] 512
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.ADD dtypes.i32 [32, 124]
126 Ops.INDEX dtypes.f32 [28, 125]
127 Ops.LOAD dtypes.f32 [126]
128 Ops.ADD dtypes.f32 [122, 127]
129 Ops.CONST dtypes.weakint [] 544
130 Ops.CAST dtypes.i32 [129] dtypes.i32
131 Ops.ADD dtypes.i32 [32, 130]
132 Ops.INDEX dtypes.f32 [28, 131]
133 Ops.LOAD dtypes.f32 [132]
134 Ops.ADD dtypes.f32 [128, 133]
135 Ops.CONST dtypes.weakint [] 576
136 Ops.CAST dtypes.i32 [135] dtypes.i32
137 Ops.ADD dtypes.i32 [32, 136]
138 Ops.INDEX dtypes.f32 [28, 137]
139 Ops.LOAD dtypes.f32 [138]
140 Ops.ADD dtypes.f32 [134, 139]
141 Ops.CONST dtypes.weakint [] 608
142 Ops.CAST dtypes.i32 [141] dtypes.i32
143 Ops.ADD dtypes.i32 [32, 142]
144 Ops.INDEX dtypes.f32 [28, 143]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.ADD dtypes.f32 [140, 145]
147 Ops.CONST dtypes.weakint [] 640
148 Ops.CAST dtypes.i32 [147] dtypes.i32
149 Ops.ADD dtypes.i32 [32, 148]
150 Ops.INDEX dtypes.f32 [28, 149]
151 Ops.LOAD dtypes.f32 [150]
152 Ops.ADD dtypes.f32 [146, 151]
153 Ops.CONST dtypes.weakint [] 672
154 Ops.CAST dtypes.i32 [153] dtypes.i32
155 Ops.ADD dtypes.i32 [32, 154]
156 Ops.INDEX dtypes.f32 [28, 155]
157 Ops.LOAD dtypes.f32 [156]
158 Ops.ADD dtypes.f32 [152, 157]
159 Ops.CONST dtypes.weakint [] 704
160 Ops.CAST dtypes.i32 [159] dtypes.i32
161 Ops.ADD dtypes.i32 [32, 160]
162 Ops.INDEX dtypes.f32 [28, 161]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.ADD dtypes.f32 [158, 163]
165 Ops.CONST dtypes.weakint [] 736
166 Ops.CAST dtypes.i32 [165] dtypes.i32
167 Ops.ADD dtypes.i32 [32, 166]
168 Ops.INDEX dtypes.f32 [28, 167]
169 Ops.LOAD dtypes.f32 [168]
170 Ops.ADD dtypes.f32 [164, 169]
171 Ops.CONST dtypes.weakint [] 768
172 Ops.CAST dtypes.i32 [171] dtypes.i32
173 Ops.ADD dtypes.i32 [32, 172]
174 Ops.INDEX dtypes.f32 [28, 173]
175 Ops.LOAD dtypes.f32 [174]
176 Ops.ADD dtypes.f32 [170, 175]
177 Ops.CONST dtypes.weakint [] 800
178 Ops.CAST dtypes.i32 [177] dtypes.i32
179 Ops.ADD dtypes.i32 [32, 178]
180 Ops.INDEX dtypes.f32 [28, 179]
181 Ops.LOAD dtypes.f32 [180]
182 Ops.ADD dtypes.f32 [176, 181]
183 Ops.CONST dtypes.weakint [] 832
184 Ops.CAST dtypes.i32 [183] dtypes.i32
185 Ops.ADD dtypes.i32 [32, 184]
186 Ops.INDEX dtypes.f32 [28, 185]
187 Ops.LOAD dtypes.f32 [186]
188 Ops.ADD dtypes.f32 [182, 187]
189 Ops.CONST dtypes.weakint [] 864
190 Ops.CAST dtypes.i32 [189] dtypes.i32
191 Ops.ADD dtypes.i32 [32, 190]
192 Ops.INDEX dtypes.f32 [28, 191]
193 Ops.LOAD dtypes.f32 [192]
194 Ops.ADD dtypes.f32 [188, 193]
195 Ops.CONST dtypes.weakint [] 896
196 Ops.CAST dtypes.i32 [195] dtypes.i32
197 Ops.ADD dtypes.i32 [32, 196]
198 Ops.INDEX dtypes.f32 [28, 197]
199 Ops.LOAD dtypes.f32 [198]
200 Ops.ADD dtypes.f32 [194, 199]
201 Ops.CONST dtypes.weakint [] 928
202 Ops.CAST dtypes.i32 [201] dtypes.i32
203 Ops.ADD dtypes.i32 [32, 202]
204 Ops.INDEX dtypes.f32 [28, 203]
205 Ops.LOAD dtypes.f32 [204]
206 Ops.ADD dtypes.f32 [200, 205]
207 Ops.CONST dtypes.weakint [] 960
208 Ops.CAST dtypes.i32 [207] dtypes.i32
209 Ops.ADD dtypes.i32 [32, 208]
210 Ops.INDEX dtypes.f32 [28, 209]
211 Ops.LOAD dtypes.f32 [210]
212 Ops.ADD dtypes.f32 [206, 211]
213 Ops.CONST dtypes.weakint [] 992
214 Ops.CAST dtypes.i32 [213] dtypes.i32
215 Ops.ADD dtypes.i32 [32, 214]
216 Ops.INDEX dtypes.f32 [28, 215]
217 Ops.LOAD dtypes.f32 [216]
218 Ops.ADD dtypes.f32 [212, 217]
219 Ops.ADD dtypes.f32 [26, 218]
220 Ops.STORE dtypes.void [25, 219]
221 Ops.END dtypes.void [220, 23]
222 Ops.AFTER dtypes.f32 [15, 221]
223 Ops.INDEX dtypes.f32 [222, 7]
224 Ops.LOAD dtypes.f32 [223]
225 Ops.STORE dtypes.void [14, 224]
226 Ops.BARRIER dtypes.void [225]
227 Ops.AFTER dtypes.i32 [12, 4, 226]
228 Ops.AFTER dtypes.i32 [227, 221]
229 Ops.RANGE dtypes.i32 [228] (AxisType.LOOP, 102)
230 Ops.AFTER dtypes.f32 [9, 229]
231 Ops.INDEX dtypes.f32 [230, 7]
232 Ops.STORE dtypes.void [231, 19]
233 Ops.AFTER dtypes.i32 [3, 229]
234 Ops.AFTER dtypes.i32 [233, 229]
235 Ops.RANGE dtypes.i32 [234] (AxisType.WEAK, 101)
236 Ops.AFTER dtypes.f32 [9, 232, 235]
237 Ops.INDEX dtypes.f32 [236, 7]
238 Ops.LOAD dtypes.f32 [237]
239 Ops.AFTER dtypes.f32 [13, 226]
240 Ops.INDEX dtypes.f32 [239, 235]
241 Ops.LOAD dtypes.f32 [240]
242 Ops.ADD dtypes.f32 [238, 241]
243 Ops.STORE dtypes.void [237, 242]
244 Ops.END dtypes.void [243, 235]
245 Ops.AFTER dtypes.f32 [9, 244]
246 Ops.INDEX dtypes.f32 [245, 7]
247 Ops.LOAD dtypes.f32 [246]
248 Ops.STORE dtypes.void [8, 247]
249 Ops.END dtypes.void [248, 229]
250 Ops.SINK dtypes.void [249] KernelInfo(name="r_32_4_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.UPCAST))), optimized=True)
251 Ops.IF dtypes.void [10]
252 Ops.ENDIF dtypes.void [251]
253 Ops.SINK dtypes.void [252] KernelInfo(name="r_32_4_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.UPCAST))), estimates=Estimates(ops=5152, lds=20736, mem=16388), optimized=True)
254 Ops.AFTER dtypes.i32 [7, 251]
255 Ops.AFTER dtypes.f32 [9, 254]
256 Ops.INDEX dtypes.f32 [255, 7]
257 Ops.AFTER dtypes.i32 [3, 254]
258 Ops.AFTER dtypes.i32 [257, 254]
259 Ops.STORE dtypes.void [256, 19]
260 Ops.RANGE dtypes.i32 [258] (AxisType.WEAK, 101)
261 Ops.AFTER dtypes.f32 [9, 259, 260]
262 Ops.INDEX dtypes.f32 [261, 7]
263 Ops.LOAD dtypes.f32 [262]
264 Ops.INDEX dtypes.f32 [239, 260]
265 Ops.LOAD dtypes.f32 [264]
266 Ops.ADD dtypes.f32 [263, 265]
267 Ops.STORE dtypes.void [262, 266]
268 Ops.END dtypes.void [267, 260]
269 Ops.AFTER dtypes.f32 [9, 268]
270 Ops.INDEX dtypes.f32 [269, 7]
271 Ops.LOAD dtypes.f32 [270]
272 Ops.STORE dtypes.void [8, 271]
273 Ops.LINEAR dtypes.void [0, 1, 27, 28, 9, 15, 2, 13, 3, 4, 6, 7, 16, 17, 18, 19, 21, 22, 29, 30, 39, 40, 45, 46, 51, 52, 57, 58, 63, 64, 69, 70, 75, 76, 81, 82, 87, 88, 93, 94, 99, 100, 105, 106, 111, 112, 117, 118, 123, 124, 129, 130, 135, 136, 141, 142, 147, 148, 153, 154, 159, 160, 165, 166, 171, 172, 177, 178, 183, 184, 189, 190, 195, 196, 201, 202, 207, 208, 213, 214, 20, 23, 24, 25, 26, 31, 32, 33, 34, 35, 36, 37, 41, 42, 43, 47, 48, 49, 53, 54, 55, 59, 60, 61, 65, 66, 67, 71, 72, 73, 77, 78, 79, 83, 84, 85, 89, 90, 91, 95, 96, 97, 101, 102, 103, 107, 108, 109, 113, 114, 115, 119, 120, 121, 125, 126, 127, 131, 132, 133, 137, 138, 139, 143, 144, 145, 149, 150, 151, 155, 156, 157, 161, 162, 163, 167, 168, 169, 173, 174, 175, 179, 180, 181, 185, 186, 187, 191, 192, 193, 197, 198, 199, 203, 204, 205, 209, 210, 211, 215, 216, 217, 38, 44, 50, 56, 62, 68, 74, 80, 86, 92, 98, 104, 110, 116, 122, 128, 134, 140, 146, 152, 158, 164, 170, 176, 182, 188, 194, 200, 206, 212, 218, 219, 220, 221, 222, 223, 224, 5, 8, 10, 14, 225, 226, 239, 6, 7, 251, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 252, 253]
274 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) r_32_4_32(float* data0_1, float* data1_4096) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[32];\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu1 = ((Lidx0<<10)+lidx0);\n    float val0 = (*(data1_4096+alu1));\n    float val1 = (*(data1_4096+(alu1+32)));\n    float val2 = (*(data1_4096+(alu1+64)));\n    float val3 = (*(data1_4096+(alu1+96)));\n    float val4 = (*(data1_4096+(alu1+128)));\n    float val5 = (*(data1_4096+(alu1+160)));\n    float val6 = (*(data1_4096+(alu1+192)));\n    float val7 = (*(data1_4096+(alu1+224)));\n    float val8 = (*(data1_4096+(alu1+256)));\n    float val9 = (*(data1_4096+(alu1+288)));\n    float val10 = (*(data1_4096+(alu1+320)));\n    float val11 = (*(data1_4096+(alu1+352)));\n    float val12 = (*(data1_4096+(alu1+384)));\n    float val13 = (*(data1_4096+(alu1+416)));\n    float val14 = (*(data1_4096+(alu1+448)));\n    float val15 = (*(data1_4096+(alu1+480)));\n    float val16 = (*(data1_4096+(alu1+512)));\n    float val17 = (*(data1_4096+(alu1+544)));\n    float val18 = (*(data1_4096+(alu1+576)));\n    float val19 = (*(data1_4096+(alu1+608)));\n    float val20 = (*(data1_4096+(alu1+640)));\n    float val21 = (*(data1_4096+(alu1+672)));\n    float val22 = (*(data1_4096+(alu1+704)));\n    float val23 = (*(data1_4096+(alu1+736)));\n    float val24 = (*(data1_4096+(alu1+768)));\n    float val25 = (*(data1_4096+(alu1+800)));\n    float val26 = (*(data1_4096+(alu1+832)));\n    float val27 = (*(data1_4096+(alu1+864)));\n    float val28 = (*(data1_4096+(alu1+896)));\n    float val29 = (*(data1_4096+(alu1+928)));\n    float val30 = (*(data1_4096+(alu1+960)));\n    float val31 = (*(data1_4096+(alu1+992)));\n    *(buf1+0) = ((*(buf1+0))+(val0+val1+val2+val3+val4+val5+val6+val7+val8+val9+val10+val11+val12+val13+val14+val15+val16+val17+val18+val19+val20+val21+val22+val23+val24+val25+val26+val27+val28+val29+val30+val31));\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 32; Lidx101++) {\n      float val32 = (*(buf2+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val32);\n    }\n    *(data0_1+0) = (*(buf0+0));\n  }\n}"
275 Ops.PROGRAM dtypes.void [253, 273, 274] ProgramInfo(local_size=(32, 1, 1), params=(%1, %28), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
276 Ops.SINK dtypes.void [250, 275]

