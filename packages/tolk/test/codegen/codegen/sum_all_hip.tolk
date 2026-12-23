# tolk D89 D487 D735 golden=85eae056a8104cda0529514b47f099b4
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 32
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.SPECIAL dtypes.i32 [11] "lidx0"
14 Ops.AFTER dtypes.f32 [12, 13]
15 Ops.INDEX dtypes.f32 [14, 3]
16 Ops.STORE dtypes.void [15, 8]
17 Ops.CONST dtypes.weakint [] 4
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 0)
20 Ops.AFTER dtypes.f32 [12, 16, 19]
21 Ops.INDEX dtypes.f32 [20, 3]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.CONST dtypes.weakint [] 4096
24 Ops.PARAM dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32)
25 Ops.CONST dtypes.weakint [] 10
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.SHL dtypes.i32 [19, 26]
28 Ops.ADD dtypes.i32 [27, 13]
29 Ops.INDEX dtypes.f32 [24, 28]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.ADD dtypes.i32 [28, 11]
32 Ops.INDEX dtypes.f32 [24, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.ADD dtypes.f32 [30, 33]
35 Ops.CONST dtypes.weakint [] 64
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.ADD dtypes.i32 [28, 36]
38 Ops.INDEX dtypes.f32 [24, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.ADD dtypes.f32 [34, 39]
41 Ops.CONST dtypes.weakint [] 96
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.ADD dtypes.i32 [28, 42]
44 Ops.INDEX dtypes.f32 [24, 43]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.ADD dtypes.f32 [40, 45]
47 Ops.CONST dtypes.weakint [] 128
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.ADD dtypes.i32 [28, 48]
50 Ops.INDEX dtypes.f32 [24, 49]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.ADD dtypes.f32 [46, 51]
53 Ops.CONST dtypes.weakint [] 160
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.ADD dtypes.i32 [28, 54]
56 Ops.INDEX dtypes.f32 [24, 55]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.ADD dtypes.f32 [52, 57]
59 Ops.CONST dtypes.weakint [] 192
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.ADD dtypes.i32 [28, 60]
62 Ops.INDEX dtypes.f32 [24, 61]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.ADD dtypes.f32 [58, 63]
65 Ops.CONST dtypes.weakint [] 224
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.ADD dtypes.i32 [28, 66]
68 Ops.INDEX dtypes.f32 [24, 67]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.ADD dtypes.f32 [64, 69]
71 Ops.CONST dtypes.weakint [] 256
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.ADD dtypes.i32 [28, 72]
74 Ops.INDEX dtypes.f32 [24, 73]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.ADD dtypes.f32 [70, 75]
77 Ops.CONST dtypes.weakint [] 288
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.ADD dtypes.i32 [28, 78]
80 Ops.INDEX dtypes.f32 [24, 79]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.ADD dtypes.f32 [76, 81]
83 Ops.CONST dtypes.weakint [] 320
84 Ops.CAST dtypes.i32 [83] dtypes.i32
85 Ops.ADD dtypes.i32 [28, 84]
86 Ops.INDEX dtypes.f32 [24, 85]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.ADD dtypes.f32 [82, 87]
89 Ops.CONST dtypes.weakint [] 352
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.ADD dtypes.i32 [28, 90]
92 Ops.INDEX dtypes.f32 [24, 91]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.ADD dtypes.f32 [88, 93]
95 Ops.CONST dtypes.weakint [] 384
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.ADD dtypes.i32 [28, 96]
98 Ops.INDEX dtypes.f32 [24, 97]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.ADD dtypes.f32 [94, 99]
101 Ops.CONST dtypes.weakint [] 416
102 Ops.CAST dtypes.i32 [101] dtypes.i32
103 Ops.ADD dtypes.i32 [28, 102]
104 Ops.INDEX dtypes.f32 [24, 103]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.ADD dtypes.f32 [100, 105]
107 Ops.CONST dtypes.weakint [] 448
108 Ops.CAST dtypes.i32 [107] dtypes.i32
109 Ops.ADD dtypes.i32 [28, 108]
110 Ops.INDEX dtypes.f32 [24, 109]
111 Ops.LOAD dtypes.f32 [110]
112 Ops.ADD dtypes.f32 [106, 111]
113 Ops.CONST dtypes.weakint [] 480
114 Ops.CAST dtypes.i32 [113] dtypes.i32
115 Ops.ADD dtypes.i32 [28, 114]
116 Ops.INDEX dtypes.f32 [24, 115]
117 Ops.LOAD dtypes.f32 [116]
118 Ops.ADD dtypes.f32 [112, 117]
119 Ops.CONST dtypes.weakint [] 512
120 Ops.CAST dtypes.i32 [119] dtypes.i32
121 Ops.ADD dtypes.i32 [28, 120]
122 Ops.INDEX dtypes.f32 [24, 121]
123 Ops.LOAD dtypes.f32 [122]
124 Ops.ADD dtypes.f32 [118, 123]
125 Ops.CONST dtypes.weakint [] 544
126 Ops.CAST dtypes.i32 [125] dtypes.i32
127 Ops.ADD dtypes.i32 [28, 126]
128 Ops.INDEX dtypes.f32 [24, 127]
129 Ops.LOAD dtypes.f32 [128]
130 Ops.ADD dtypes.f32 [124, 129]
131 Ops.CONST dtypes.weakint [] 576
132 Ops.CAST dtypes.i32 [131] dtypes.i32
133 Ops.ADD dtypes.i32 [28, 132]
134 Ops.INDEX dtypes.f32 [24, 133]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.ADD dtypes.f32 [130, 135]
137 Ops.CONST dtypes.weakint [] 608
138 Ops.CAST dtypes.i32 [137] dtypes.i32
139 Ops.ADD dtypes.i32 [28, 138]
140 Ops.INDEX dtypes.f32 [24, 139]
141 Ops.LOAD dtypes.f32 [140]
142 Ops.ADD dtypes.f32 [136, 141]
143 Ops.CONST dtypes.weakint [] 640
144 Ops.CAST dtypes.i32 [143] dtypes.i32
145 Ops.ADD dtypes.i32 [28, 144]
146 Ops.INDEX dtypes.f32 [24, 145]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.ADD dtypes.f32 [142, 147]
149 Ops.CONST dtypes.weakint [] 672
150 Ops.CAST dtypes.i32 [149] dtypes.i32
151 Ops.ADD dtypes.i32 [28, 150]
152 Ops.INDEX dtypes.f32 [24, 151]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.ADD dtypes.f32 [148, 153]
155 Ops.CONST dtypes.weakint [] 704
156 Ops.CAST dtypes.i32 [155] dtypes.i32
157 Ops.ADD dtypes.i32 [28, 156]
158 Ops.INDEX dtypes.f32 [24, 157]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.ADD dtypes.f32 [154, 159]
161 Ops.CONST dtypes.weakint [] 736
162 Ops.CAST dtypes.i32 [161] dtypes.i32
163 Ops.ADD dtypes.i32 [28, 162]
164 Ops.INDEX dtypes.f32 [24, 163]
165 Ops.LOAD dtypes.f32 [164]
166 Ops.ADD dtypes.f32 [160, 165]
167 Ops.CONST dtypes.weakint [] 768
168 Ops.CAST dtypes.i32 [167] dtypes.i32
169 Ops.ADD dtypes.i32 [28, 168]
170 Ops.INDEX dtypes.f32 [24, 169]
171 Ops.LOAD dtypes.f32 [170]
172 Ops.ADD dtypes.f32 [166, 171]
173 Ops.CONST dtypes.weakint [] 800
174 Ops.CAST dtypes.i32 [173] dtypes.i32
175 Ops.ADD dtypes.i32 [28, 174]
176 Ops.INDEX dtypes.f32 [24, 175]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.ADD dtypes.f32 [172, 177]
179 Ops.CONST dtypes.weakint [] 832
180 Ops.CAST dtypes.i32 [179] dtypes.i32
181 Ops.ADD dtypes.i32 [28, 180]
182 Ops.INDEX dtypes.f32 [24, 181]
183 Ops.LOAD dtypes.f32 [182]
184 Ops.ADD dtypes.f32 [178, 183]
185 Ops.CONST dtypes.weakint [] 864
186 Ops.CAST dtypes.i32 [185] dtypes.i32
187 Ops.ADD dtypes.i32 [28, 186]
188 Ops.INDEX dtypes.f32 [24, 187]
189 Ops.LOAD dtypes.f32 [188]
190 Ops.ADD dtypes.f32 [184, 189]
191 Ops.CONST dtypes.weakint [] 896
192 Ops.CAST dtypes.i32 [191] dtypes.i32
193 Ops.ADD dtypes.i32 [28, 192]
194 Ops.INDEX dtypes.f32 [24, 193]
195 Ops.LOAD dtypes.f32 [194]
196 Ops.ADD dtypes.f32 [190, 195]
197 Ops.CONST dtypes.weakint [] 928
198 Ops.CAST dtypes.i32 [197] dtypes.i32
199 Ops.ADD dtypes.i32 [28, 198]
200 Ops.INDEX dtypes.f32 [24, 199]
201 Ops.LOAD dtypes.f32 [200]
202 Ops.ADD dtypes.f32 [196, 201]
203 Ops.CONST dtypes.weakint [] 960
204 Ops.CAST dtypes.i32 [203] dtypes.i32
205 Ops.ADD dtypes.i32 [28, 204]
206 Ops.INDEX dtypes.f32 [24, 205]
207 Ops.LOAD dtypes.f32 [206]
208 Ops.ADD dtypes.f32 [202, 207]
209 Ops.CONST dtypes.weakint [] 992
210 Ops.CAST dtypes.i32 [209] dtypes.i32
211 Ops.ADD dtypes.i32 [28, 210]
212 Ops.INDEX dtypes.f32 [24, 211]
213 Ops.LOAD dtypes.f32 [212]
214 Ops.ADD dtypes.f32 [208, 213]
215 Ops.ADD dtypes.f32 [22, 214]
216 Ops.STORE dtypes.void [21, 215]
217 Ops.END dtypes.void [216, 19]
218 Ops.AFTER dtypes.i32 [11, 217]
219 Ops.RANGE dtypes.i32 [218] (AxisType.WEAK, 101)
220 Ops.AFTER dtypes.f32 [5, 9, 219]
221 Ops.INDEX dtypes.f32 [220, 3]
222 Ops.LOAD dtypes.f32 [221]
223 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
224 Ops.INDEX dtypes.f32 [223, 13]
225 Ops.AFTER dtypes.f32 [12, 217]
226 Ops.INDEX dtypes.f32 [225, 3]
227 Ops.LOAD dtypes.f32 [226]
228 Ops.STORE dtypes.void [224, 227]
229 Ops.BARRIER dtypes.void [228]
230 Ops.AFTER dtypes.f32 [223, 229]
231 Ops.INDEX dtypes.f32 [230, 219]
232 Ops.LOAD dtypes.f32 [231]
233 Ops.ADD dtypes.f32 [222, 232]
234 Ops.STORE dtypes.void [221, 233]
235 Ops.END dtypes.void [234, 219]
236 Ops.AFTER dtypes.f32 [5, 235]
237 Ops.INDEX dtypes.f32 [236, 3]
238 Ops.LOAD dtypes.f32 [237]
239 Ops.CMPEQ dtypes.bool [13, 3]
240 Ops.STORE dtypes.void [4, 238, 239]
241 Ops.SINK dtypes.void [240] KernelInfo(name="r_32_4_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.UPCAST))), optimized=True)
242 Ops.STORE dtypes.void [4, 238]
243 Ops.SINK dtypes.void [242] KernelInfo(name="r_32_4_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.UPCAST))), estimates=Estimates(ops=5152, lds=20736, mem=16388), optimized=True)
244 Ops.IF dtypes.void [239, 4]
245 Ops.ENDIF dtypes.void [244]
246 Ops.LINEAR dtypes.void [0, 1, 23, 24, 5, 12, 10, 223, 2, 3, 7, 8, 11, 13, 14, 15, 17, 18, 25, 26, 35, 36, 41, 42, 47, 48, 53, 54, 59, 60, 65, 66, 71, 72, 77, 78, 83, 84, 89, 90, 95, 96, 101, 102, 107, 108, 113, 114, 119, 120, 125, 126, 131, 132, 137, 138, 143, 144, 149, 150, 155, 156, 161, 162, 167, 168, 173, 174, 179, 180, 185, 186, 191, 192, 197, 198, 203, 204, 209, 210, 16, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32, 33, 37, 38, 39, 43, 44, 45, 49, 50, 51, 55, 56, 57, 61, 62, 63, 67, 68, 69, 73, 74, 75, 79, 80, 81, 85, 86, 87, 91, 92, 93, 97, 98, 99, 103, 104, 105, 109, 110, 111, 115, 116, 117, 121, 122, 123, 127, 128, 129, 133, 134, 135, 139, 140, 141, 145, 146, 147, 151, 152, 153, 157, 158, 159, 163, 164, 165, 169, 170, 171, 175, 176, 177, 181, 182, 183, 187, 188, 189, 193, 194, 195, 199, 200, 201, 205, 206, 207, 211, 212, 213, 34, 40, 46, 52, 58, 64, 70, 76, 82, 88, 94, 100, 106, 112, 118, 124, 130, 136, 142, 148, 154, 160, 166, 172, 178, 184, 190, 196, 202, 208, 214, 215, 216, 217, 225, 226, 227, 6, 218, 224, 228, 229, 230, 9, 219, 220, 221, 222, 231, 232, 233, 234, 235, 236, 237, 238, 4, 239, 244, 242, 245, 243]
247 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) r_32_4_32(float* data0_1, float* data1_4096) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[32];\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu1 = ((Lidx0<<10)+lidx0);\n    float val0 = (*(data1_4096+alu1));\n    float val1 = (*(data1_4096+(alu1+32)));\n    float val2 = (*(data1_4096+(alu1+64)));\n    float val3 = (*(data1_4096+(alu1+96)));\n    float val4 = (*(data1_4096+(alu1+128)));\n    float val5 = (*(data1_4096+(alu1+160)));\n    float val6 = (*(data1_4096+(alu1+192)));\n    float val7 = (*(data1_4096+(alu1+224)));\n    float val8 = (*(data1_4096+(alu1+256)));\n    float val9 = (*(data1_4096+(alu1+288)));\n    float val10 = (*(data1_4096+(alu1+320)));\n    float val11 = (*(data1_4096+(alu1+352)));\n    float val12 = (*(data1_4096+(alu1+384)));\n    float val13 = (*(data1_4096+(alu1+416)));\n    float val14 = (*(data1_4096+(alu1+448)));\n    float val15 = (*(data1_4096+(alu1+480)));\n    float val16 = (*(data1_4096+(alu1+512)));\n    float val17 = (*(data1_4096+(alu1+544)));\n    float val18 = (*(data1_4096+(alu1+576)));\n    float val19 = (*(data1_4096+(alu1+608)));\n    float val20 = (*(data1_4096+(alu1+640)));\n    float val21 = (*(data1_4096+(alu1+672)));\n    float val22 = (*(data1_4096+(alu1+704)));\n    float val23 = (*(data1_4096+(alu1+736)));\n    float val24 = (*(data1_4096+(alu1+768)));\n    float val25 = (*(data1_4096+(alu1+800)));\n    float val26 = (*(data1_4096+(alu1+832)));\n    float val27 = (*(data1_4096+(alu1+864)));\n    float val28 = (*(data1_4096+(alu1+896)));\n    float val29 = (*(data1_4096+(alu1+928)));\n    float val30 = (*(data1_4096+(alu1+960)));\n    float val31 = (*(data1_4096+(alu1+992)));\n    *(buf1+0) = ((*(buf1+0))+(val0+val1+val2+val3+val4+val5+val6+val7+val8+val9+val10+val11+val12+val13+val14+val15+val16+val17+val18+val19+val20+val21+val22+val23+val24+val25+val26+val27+val28+val29+val30+val31));\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 32; Lidx101++) {\n    float val32 = (*(buf2+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val32);\n  }\n  if ((lidx0==0)) {\n    *(data0_1+0) = (*(buf0+0));\n  }\n}"
248 Ops.PROGRAM dtypes.void [243, 246, 247] ProgramInfo(local_size=(32, 1, 1), params=(%1, %24), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
249 Ops.SINK dtypes.void [241, 248]

