# tolk D25 D80 D141 D151 golden=d9adef1eeeb2861d3079989e19dc8c5b
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 96
2 Ops.CONST dtypes.weakint [] 32
3 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
4 Ops.BITCAST dtypes.u64 [3] dtypes.u64
5 Ops.CONST dtypes.weakint [] 0
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.INDEX dtypes.u64 [4, 6]
8 Ops.LOAD dtypes.u64 [7]
9 Ops.REFPARAM dtypes.f32 [1, 8] ParamArg(slot=0, dtype=dtypes.f32)
10 Ops.CONST dtypes.weakint [] 2
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.CONST dtypes.weakint [] 48
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.MUL dtypes.i32 [12, 14]
16 Ops.BITCAST dtypes.i32 [3] dtypes.i32
17 Ops.CONST dtypes.weakint [] 4
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.i32 [16, 18]
20 Ops.LOAD dtypes.i32 [19]
21 Ops.CONST dtypes.weakint [] 5
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.i32 [16, 22]
24 Ops.LOAD dtypes.i32 [23]
25 Ops.SUB dtypes.i32 [24, 20]
26 Ops.AFTER dtypes.i32 [25, 12]
27 Ops.RANGE dtypes.i32 [26] (AxisType.WEAK, 1)
28 Ops.ADD dtypes.i32 [20, 27]
29 Ops.SHL dtypes.i32 [28, 18]
30 Ops.ADD dtypes.i32 [15, 29]
31 Ops.SHRINK dtypes.f32 [9, 30, 18]
32 Ops.CONST dtypes.weakint [] 1
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.INDEX dtypes.u64 [4, 33]
35 Ops.LOAD dtypes.u64 [34]
36 Ops.REFPARAM dtypes.f32 [1, 35] ParamArg(slot=1, dtype=dtypes.f32)
37 Ops.ADD dtypes.i32 [15, 28]
38 Ops.INDEX dtypes.f32 [36, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CONST dtypes.weakint [] 3
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.ADD dtypes.i32 [37, 41]
43 Ops.INDEX dtypes.f32 [36, 42]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.CONST dtypes.weakint [] 6
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.ADD dtypes.i32 [37, 46]
48 Ops.INDEX dtypes.f32 [36, 47]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.CONST dtypes.weakint [] 9
51 Ops.CAST dtypes.i32 [50] dtypes.i32
52 Ops.ADD dtypes.i32 [37, 51]
53 Ops.INDEX dtypes.f32 [36, 52]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.STACK dtypes.f32 [39, 44, 49, 54]
56 Ops.STORE dtypes.void [31, 55]
57 Ops.ADD dtypes.i32 [30, 18]
58 Ops.SHRINK dtypes.f32 [9, 57, 18]
59 Ops.CONST dtypes.weakint [] 12
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.ADD dtypes.i32 [37, 60]
62 Ops.INDEX dtypes.f32 [36, 61]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.CONST dtypes.weakint [] 15
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.ADD dtypes.i32 [37, 65]
67 Ops.INDEX dtypes.f32 [36, 66]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.CONST dtypes.weakint [] 18
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.ADD dtypes.i32 [37, 70]
72 Ops.INDEX dtypes.f32 [36, 71]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.CONST dtypes.weakint [] 21
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.ADD dtypes.i32 [37, 75]
77 Ops.INDEX dtypes.f32 [36, 76]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.STACK dtypes.f32 [63, 68, 73, 78]
80 Ops.STORE dtypes.void [58, 79]
81 Ops.CONST dtypes.weakint [] 8
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.ADD dtypes.i32 [30, 82]
84 Ops.SHRINK dtypes.f32 [9, 83, 18]
85 Ops.CONST dtypes.weakint [] 24
86 Ops.CAST dtypes.i32 [85] dtypes.i32
87 Ops.ADD dtypes.i32 [37, 86]
88 Ops.INDEX dtypes.f32 [36, 87]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.CONST dtypes.weakint [] 27
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.ADD dtypes.i32 [37, 91]
93 Ops.INDEX dtypes.f32 [36, 92]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.CONST dtypes.weakint [] 30
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.ADD dtypes.i32 [37, 96]
98 Ops.INDEX dtypes.f32 [36, 97]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.CONST dtypes.weakint [] 33
101 Ops.CAST dtypes.i32 [100] dtypes.i32
102 Ops.ADD dtypes.i32 [37, 101]
103 Ops.INDEX dtypes.f32 [36, 102]
104 Ops.LOAD dtypes.f32 [103]
105 Ops.STACK dtypes.f32 [89, 94, 99, 104]
106 Ops.STORE dtypes.void [84, 105]
107 Ops.ADD dtypes.i32 [30, 60]
108 Ops.SHRINK dtypes.f32 [9, 107, 18]
109 Ops.CONST dtypes.weakint [] 36
110 Ops.CAST dtypes.i32 [109] dtypes.i32
111 Ops.ADD dtypes.i32 [37, 110]
112 Ops.INDEX dtypes.f32 [36, 111]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.CONST dtypes.weakint [] 39
115 Ops.CAST dtypes.i32 [114] dtypes.i32
116 Ops.ADD dtypes.i32 [37, 115]
117 Ops.INDEX dtypes.f32 [36, 116]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.CONST dtypes.weakint [] 42
120 Ops.CAST dtypes.i32 [119] dtypes.i32
121 Ops.ADD dtypes.i32 [37, 120]
122 Ops.INDEX dtypes.f32 [36, 121]
123 Ops.LOAD dtypes.f32 [122]
124 Ops.CONST dtypes.weakint [] 45
125 Ops.CAST dtypes.i32 [124] dtypes.i32
126 Ops.ADD dtypes.i32 [37, 125]
127 Ops.INDEX dtypes.f32 [36, 126]
128 Ops.LOAD dtypes.f32 [127]
129 Ops.STACK dtypes.f32 [113, 118, 123, 128]
130 Ops.STORE dtypes.void [108, 129]
131 Ops.AFTER dtypes.void [0, 56, 80, 106, 130]
132 Ops.END dtypes.void [131, 27]
133 Ops.END dtypes.void [132, 12]
134 Ops.SINK dtypes.void [133] KernelInfo(name="E_2_3_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.UPCAST)),), estimates=Estimates(lds=768, mem=768), optimized=True, split=(3, 2, 3))
135 Ops.LINEAR dtypes.void [2, 3, 4, 5, 6, 7, 8, 16, 17, 18, 19, 20, 21, 22, 23, 24, 32, 33, 34, 35, 0, 1, 9, 10, 11, 13, 14, 25, 36, 40, 41, 45, 46, 50, 51, 59, 60, 64, 65, 69, 70, 74, 75, 81, 82, 85, 86, 90, 91, 95, 96, 100, 101, 109, 110, 114, 115, 119, 120, 124, 125, 12, 15, 26, 27, 28, 37, 38, 39, 42, 43, 44, 47, 48, 49, 52, 53, 54, 61, 62, 63, 66, 67, 68, 71, 72, 73, 76, 77, 78, 87, 88, 89, 92, 93, 94, 97, 98, 99, 102, 103, 104, 111, 112, 113, 116, 117, 118, 121, 122, 123, 126, 127, 128, 29, 30, 31, 55, 57, 58, 79, 83, 84, 105, 107, 108, 129, 56, 80, 106, 130, 131, 132, 133, 134]
136 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_2_3_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {\n    int alu0 = (Lidx0*48);\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu1 = (val1+Lidx1);\n      int alu2 = (alu0+alu1);\n      float val4 = (*(((float*)(val3))+alu2));\n      float val5 = (*(((float*)(val3))+(alu2+3)));\n      float val6 = (*(((float*)(val3))+(alu2+6)));\n      float val7 = (*(((float*)(val3))+(alu2+9)));\n      float val8 = (*(((float*)(val3))+(alu2+12)));\n      float val9 = (*(((float*)(val3))+(alu2+15)));\n      float val10 = (*(((float*)(val3))+(alu2+18)));\n      float val11 = (*(((float*)(val3))+(alu2+21)));\n      float val12 = (*(((float*)(val3))+(alu2+24)));\n      float val13 = (*(((float*)(val3))+(alu2+27)));\n      float val14 = (*(((float*)(val3))+(alu2+30)));\n      float val15 = (*(((float*)(val3))+(alu2+33)));\n      float val16 = (*(((float*)(val3))+(alu2+36)));\n      float val17 = (*(((float*)(val3))+(alu2+39)));\n      float val18 = (*(((float*)(val3))+(alu2+42)));\n      float val19 = (*(((float*)(val3))+(alu2+45)));\n      int alu3 = (alu0+(alu1<<4));\n      *((float4*)((((float*)(val0))+alu3))) = (float4){val4,val5,val6,val7};\n      *((float4*)((((float*)(val0))+(alu3+4)))) = (float4){val8,val9,val10,val11};\n      *((float4*)((((float*)(val0))+(alu3+8)))) = (float4){val12,val13,val14,val15};\n      *((float4*)((((float*)(val0))+(alu3+12)))) = (float4){val16,val17,val18,val19};\n    }\n  }\n}\n"
137 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_2_3_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {\n    int alu0 = (Lidx0*48);\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu1 = (val1+Lidx1);\n      int alu2 = (alu0+alu1);\n      float val4 = (*(((float*)(val3))+alu2));\n      float val5 = (*(((float*)(val3))+(alu2+3)));\n      float val6 = (*(((float*)(val3))+(alu2+6)));\n      float val7 = (*(((float*)(val3))+(alu2+9)));\n      float val8 = (*(((float*)(val3))+(alu2+12)));\n      float val9 = (*(((float*)(val3))+(alu2+15)));\n      float val10 = (*(((float*)(val3))+(alu2+18)));\n      float val11 = (*(((float*)(val3))+(alu2+21)));\n      float val12 = (*(((float*)(val3))+(alu2+24)));\n      float val13 = (*(((float*)(val3))+(alu2+27)));\n      float val14 = (*(((float*)(val3))+(alu2+30)));\n      float val15 = (*(((float*)(val3))+(alu2+33)));\n      float val16 = (*(((float*)(val3))+(alu2+36)));\n      float val17 = (*(((float*)(val3))+(alu2+39)));\n      float val18 = (*(((float*)(val3))+(alu2+42)));\n      float val19 = (*(((float*)(val3))+(alu2+45)));\n      int alu3 = (alu0+(alu1<<4));\n      *((float4*)((((float*)(val0))+alu3))) = (float4){val4,val5,val6,val7};\n      *((float4*)((((float*)(val0))+(alu3+4)))) = (float4){val8,val9,val10,val11};\n      *((float4*)((((float*)(val0))+(alu3+8)))) = (float4){val12,val13,val14,val15};\n      *((float4*)((((float*)(val0))+(alu3+12)))) = (float4){val16,val17,val18,val19};\n    }\n  }\n}\n"
138 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
139 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
140 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 3), name="block_lo", addrspace=AddrSpace.ALU)
141 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 3), name="block_hi", addrspace=AddrSpace.ALU)
142 Ops.PROGRAM dtypes.void [134, 135, 136, 137] ProgramInfo(global_size=(3, 1, 1), params=(%138, %139, %140, %141), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
143 Ops.CONST dtypes.weakint [] 512
144 Ops.ALLOC dtypes.i8 [143] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
145 Ops.CONST dtypes.weakint [] 384
146 Ops.SHRINK dtypes.i8 [144, 5, 145]
147 Ops.BITCAST dtypes.f32 [146] dtypes.f32
148 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
149 Ops.CALL dtypes.void [142, 147, 148] CallInfo()
150 Ops.CONST dtypes.weakint [] 40
151 Ops.PARAM dtypes.u8 [150] ParamArg(slot=0, dtype=dtypes.u8, name="args")
152 Ops.BITCAST dtypes.u64 [151] dtypes.u64
153 Ops.INDEX dtypes.u64 [152, 6]
154 Ops.LOAD dtypes.u64 [153]
155 Ops.REFPARAM dtypes.f32 [32, 154] ParamArg(slot=0, dtype=dtypes.f32)
156 Ops.INDEX dtypes.f32 [155, 6]
157 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
158 Ops.SHRINK dtypes.f32 [157, 6, 11]
159 Ops.CONST dtypes.weakfloat [] 0.0
160 Ops.CAST dtypes.f32 [159] dtypes.f32
161 Ops.STACK dtypes.f32 [160, 160]
162 Ops.STORE dtypes.void [158, 161]
163 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 3, 0, 0)
164 Ops.AFTER dtypes.i32 [18, 163]
165 Ops.RANGE dtypes.i32 [164] (AxisType.WEAK, 3, 0, 1)
166 Ops.AFTER dtypes.f32 [157, 162, 163, 165]
167 Ops.SHRINK dtypes.f32 [166, 6, 11]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.INDEX dtypes.f32 [168, 6]
170 Ops.BUFFER dtypes.f32 [81] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
171 Ops.AFTER dtypes.f32 [170, 165, 163]
172 Ops.SHRINK dtypes.f32 [171, 6, 18]
173 Ops.STACK dtypes.f32 [160, 160, 160, 160]
174 Ops.STORE dtypes.void [172, 173]
175 Ops.SHRINK dtypes.f32 [171, 18, 18]
176 Ops.STORE dtypes.void [175, 173]
177 Ops.AFTER dtypes.i32 [41, 165]
178 Ops.RANGE dtypes.i32 [177] (AxisType.WEAK, 0)
179 Ops.AFTER dtypes.i32 [41, 178]
180 Ops.RANGE dtypes.i32 [179] (AxisType.WEAK, 1)
181 Ops.AFTER dtypes.i32 [41, 180]
182 Ops.RANGE dtypes.i32 [181] (AxisType.WEAK, 2)
183 Ops.AFTER dtypes.f32 [170, 174, 176, 178, 180, 182]
184 Ops.SHRINK dtypes.f32 [183, 6, 18]
185 Ops.INDEX dtypes.u64 [152, 33]
186 Ops.LOAD dtypes.u64 [185]
187 Ops.REFPARAM dtypes.f32 [1, 186] ParamArg(slot=1, dtype=dtypes.f32)
188 Ops.SHL dtypes.i32 [180, 11]
189 Ops.SHL dtypes.i32 [165, 11]
190 Ops.ADD dtypes.i32 [188, 189]
191 Ops.ADD dtypes.i32 [190, 182]
192 Ops.SHL dtypes.i32 [178, 18]
193 Ops.ADD dtypes.i32 [191, 192]
194 Ops.CONST dtypes.weakint [] -5
195 Ops.CAST dtypes.i32 [194] dtypes.i32
196 Ops.ADD dtypes.i32 [193, 195]
197 Ops.INDEX dtypes.f32 [187, 196]
198 Ops.CMPLT dtypes.bool [6, 182]
199 Ops.ADD dtypes.i32 [180, 165]
200 Ops.CMPLT dtypes.bool [6, 199]
201 Ops.AND dtypes.bool [198, 200]
202 Ops.CMPLT dtypes.bool [199, 22]
203 Ops.AND dtypes.bool [201, 202]
204 Ops.LOAD dtypes.f32 [197, 160, 203]
205 Ops.CONST dtypes.weakint [] -4
206 Ops.CAST dtypes.i32 [205] dtypes.i32
207 Ops.ADD dtypes.i32 [193, 206]
208 Ops.INDEX dtypes.f32 [187, 207]
209 Ops.AND dtypes.bool [200, 202]
210 Ops.LOAD dtypes.f32 [208, 160, 209]
211 Ops.CONST dtypes.weakint [] -3
212 Ops.CAST dtypes.i32 [211] dtypes.i32
213 Ops.ADD dtypes.i32 [193, 212]
214 Ops.INDEX dtypes.f32 [187, 213]
215 Ops.LOAD dtypes.f32 [214, 160, 209]
216 Ops.CONST dtypes.weakint [] -2
217 Ops.CAST dtypes.i32 [216] dtypes.i32
218 Ops.ADD dtypes.i32 [193, 217]
219 Ops.INDEX dtypes.f32 [187, 218]
220 Ops.CMPLT dtypes.bool [182, 11]
221 Ops.AND dtypes.bool [200, 220]
222 Ops.AND dtypes.bool [221, 202]
223 Ops.LOAD dtypes.f32 [219, 160, 222]
224 Ops.STACK dtypes.f32 [204, 210, 215, 223]
225 Ops.CONST dtypes.weakint [] 108
226 Ops.INDEX dtypes.u64 [152, 11]
227 Ops.LOAD dtypes.u64 [226]
228 Ops.REFPARAM dtypes.f32 [225, 227] ParamArg(slot=2, dtype=dtypes.f32)
229 Ops.MUL dtypes.i32 [180, 41]
230 Ops.ADD dtypes.i32 [229, 182]
231 Ops.MUL dtypes.i32 [178, 51]
232 Ops.ADD dtypes.i32 [230, 231]
233 Ops.MUL dtypes.i32 [163, 91]
234 Ops.ADD dtypes.i32 [232, 233]
235 Ops.INDEX dtypes.f32 [228, 234]
236 Ops.LOAD dtypes.f32 [235]
237 Ops.STACK dtypes.f32 [236, 236, 236, 236]
238 Ops.LOAD dtypes.f32 [184]
239 Ops.MULACC dtypes.f32 [224, 237, 238]
240 Ops.STORE dtypes.void [184, 239]
241 Ops.SHRINK dtypes.f32 [183, 18, 18]
242 Ops.CONST dtypes.weakint [] 43
243 Ops.CAST dtypes.i32 [242] dtypes.i32
244 Ops.ADD dtypes.i32 [193, 243]
245 Ops.INDEX dtypes.f32 [187, 244]
246 Ops.LOAD dtypes.f32 [245, 160, 203]
247 Ops.CONST dtypes.weakint [] 44
248 Ops.CAST dtypes.i32 [247] dtypes.i32
249 Ops.ADD dtypes.i32 [193, 248]
250 Ops.INDEX dtypes.f32 [187, 249]
251 Ops.LOAD dtypes.f32 [250, 160, 209]
252 Ops.ADD dtypes.i32 [193, 125]
253 Ops.INDEX dtypes.f32 [187, 252]
254 Ops.LOAD dtypes.f32 [253, 160, 209]
255 Ops.CONST dtypes.weakint [] 46
256 Ops.CAST dtypes.i32 [255] dtypes.i32
257 Ops.ADD dtypes.i32 [193, 256]
258 Ops.INDEX dtypes.f32 [187, 257]
259 Ops.LOAD dtypes.f32 [258, 160, 222]
260 Ops.STACK dtypes.f32 [246, 251, 254, 259]
261 Ops.LOAD dtypes.f32 [241]
262 Ops.MULACC dtypes.f32 [260, 237, 261]
263 Ops.STORE dtypes.void [241, 262]
264 Ops.AFTER dtypes.void [0, 240, 263]
265 Ops.END dtypes.void [264, 182]
266 Ops.END dtypes.void [265, 180]
267 Ops.END dtypes.void [266, 178]
268 Ops.AFTER dtypes.f32 [170, 267]
269 Ops.SHRINK dtypes.f32 [268, 6, 18]
270 Ops.LOAD dtypes.f32 [269]
271 Ops.INDEX dtypes.f32 [270, 41]
272 Ops.INDEX dtypes.u64 [152, 41]
273 Ops.LOAD dtypes.u64 [272]
274 Ops.REFPARAM dtypes.f32 [17, 273] ParamArg(slot=3, dtype=dtypes.f32)
275 Ops.INDEX dtypes.f32 [274, 163]
276 Ops.LOAD dtypes.f32 [275]
277 Ops.ADD dtypes.f32 [271, 276]
278 Ops.CMPLT dtypes.bool [160, 277]
279 Ops.WHERE dtypes.f32 [278, 277, 160]
280 Ops.CONST dtypes.weakint [] 128
281 Ops.INDEX dtypes.u64 [152, 18]
282 Ops.LOAD dtypes.u64 [281]
283 Ops.REFPARAM dtypes.f32 [280, 282] ParamArg(slot=4, dtype=dtypes.f32)
284 Ops.SHL dtypes.i32 [163, 18]
285 Ops.ADD dtypes.i32 [284, 189]
286 Ops.SHRINK dtypes.f32 [283, 285, 18]
287 Ops.LOAD dtypes.f32 [286]
288 Ops.INDEX dtypes.f32 [287, 41]
289 Ops.INDEX dtypes.f32 [270, 11]
290 Ops.ADD dtypes.f32 [289, 276]
291 Ops.CMPLT dtypes.bool [160, 290]
292 Ops.WHERE dtypes.f32 [291, 290, 160]
293 Ops.INDEX dtypes.f32 [287, 11]
294 Ops.INDEX dtypes.f32 [270, 33]
295 Ops.ADD dtypes.f32 [294, 276]
296 Ops.CMPLT dtypes.bool [160, 295]
297 Ops.WHERE dtypes.f32 [296, 295, 160]
298 Ops.INDEX dtypes.f32 [287, 33]
299 Ops.INDEX dtypes.f32 [270, 6]
300 Ops.ADD dtypes.f32 [299, 276]
301 Ops.CMPLT dtypes.bool [160, 300]
302 Ops.WHERE dtypes.f32 [301, 300, 160]
303 Ops.INDEX dtypes.f32 [287, 6]
304 Ops.MUL dtypes.f32 [302, 303]
305 Ops.MULACC dtypes.f32 [297, 298, 304]
306 Ops.MULACC dtypes.f32 [292, 293, 305]
307 Ops.MULACC dtypes.f32 [279, 288, 306]
308 Ops.ADD dtypes.f32 [169, 307]
309 Ops.INDEX dtypes.f32 [168, 33]
310 Ops.SHRINK dtypes.f32 [268, 18, 18]
311 Ops.LOAD dtypes.f32 [310]
312 Ops.INDEX dtypes.f32 [311, 41]
313 Ops.ADD dtypes.f32 [312, 276]
314 Ops.CMPLT dtypes.bool [160, 313]
315 Ops.WHERE dtypes.f32 [314, 313, 160]
316 Ops.CONST dtypes.weakint [] 64
317 Ops.CAST dtypes.i32 [316] dtypes.i32
318 Ops.ADD dtypes.i32 [285, 317]
319 Ops.SHRINK dtypes.f32 [283, 318, 18]
320 Ops.LOAD dtypes.f32 [319]
321 Ops.INDEX dtypes.f32 [320, 41]
322 Ops.INDEX dtypes.f32 [311, 11]
323 Ops.ADD dtypes.f32 [322, 276]
324 Ops.CMPLT dtypes.bool [160, 323]
325 Ops.WHERE dtypes.f32 [324, 323, 160]
326 Ops.INDEX dtypes.f32 [320, 11]
327 Ops.INDEX dtypes.f32 [311, 33]
328 Ops.ADD dtypes.f32 [327, 276]
329 Ops.CMPLT dtypes.bool [160, 328]
330 Ops.WHERE dtypes.f32 [329, 328, 160]
331 Ops.INDEX dtypes.f32 [320, 33]
332 Ops.INDEX dtypes.f32 [311, 6]
333 Ops.ADD dtypes.f32 [332, 276]
334 Ops.CMPLT dtypes.bool [160, 333]
335 Ops.WHERE dtypes.f32 [334, 333, 160]
336 Ops.INDEX dtypes.f32 [320, 6]
337 Ops.MUL dtypes.f32 [335, 336]
338 Ops.MULACC dtypes.f32 [330, 331, 337]
339 Ops.MULACC dtypes.f32 [325, 326, 338]
340 Ops.MULACC dtypes.f32 [315, 321, 339]
341 Ops.ADD dtypes.f32 [309, 340]
342 Ops.STACK dtypes.f32 [308, 341]
343 Ops.STORE dtypes.void [167, 342]
344 Ops.AFTER dtypes.void [0, 343]
345 Ops.END dtypes.void [344, 165]
346 Ops.END dtypes.void [345, 163]
347 Ops.AFTER dtypes.f32 [157, 346]
348 Ops.SHRINK dtypes.f32 [347, 6, 11]
349 Ops.LOAD dtypes.f32 [348]
350 Ops.INDEX dtypes.f32 [349, 6]
351 Ops.INDEX dtypes.f32 [349, 33]
352 Ops.ADD dtypes.f32 [350, 351]
353 Ops.CONST dtypes.weakfloat [] 0.5
354 Ops.CAST dtypes.f32 [353] dtypes.f32
355 Ops.MUL dtypes.f32 [352, 354]
356 Ops.STORE dtypes.void [156, 355]
357 Ops.SINK dtypes.void [356] KernelInfo(name="r_3_3_3_4_4_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=6, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=5, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=10722, lds=16084, mem=1348), optimized=True)
358 Ops.LINEAR dtypes.void [150, 151, 10, 157, 81, 170, 32, 152, 33, 185, 186, 11, 226, 227, 40, 41, 272, 273, 17, 18, 281, 282, 5, 6, 0, 158, 159, 160, 161, 173, 1, 187, 194, 195, 21, 22, 205, 206, 211, 212, 216, 217, 225, 228, 50, 51, 90, 91, 242, 243, 247, 248, 124, 125, 255, 256, 274, 280, 283, 316, 317, 162, 163, 275, 276, 164, 233, 284, 165, 171, 172, 175, 177, 189, 174, 176, 178, 179, 192, 231, 180, 181, 188, 190, 199, 200, 202, 209, 229, 182, 191, 193, 196, 197, 198, 201, 203, 204, 207, 208, 210, 213, 214, 215, 218, 219, 220, 221, 222, 223, 230, 232, 234, 235, 236, 183, 184, 238, 244, 245, 246, 249, 250, 251, 252, 253, 254, 257, 258, 259, 241, 261, 224, 237, 239, 260, 262, 240, 263, 264, 265, 266, 267, 166, 167, 168, 268, 269, 270, 285, 286, 287, 310, 311, 318, 319, 320, 169, 271, 277, 278, 279, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 312, 313, 314, 315, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 153, 154, 347, 348, 349, 155, 156, 350, 351, 352, 353, 354, 355, 356, 357]
359 Ops.SOURCE dtypes.void [] "typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float4 tolk_lanes_fma(float4 a, float4 b, float4 c) { return (float4){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_3_3_3_4_4_2_4(unsigned char* restrict args_40) {\n  float buf0[2];\n  float buf1[8];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val1 = (*(((unsigned long*)(args_40))+2));\n  unsigned long val2 = (*(((unsigned long*)(args_40))+3));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+4));\n  float4 cast0 = (float4){0.0f,0.0f,0.0f,0.0f};\n  *((float2*)((buf0+0))) = (float2){0.0f,0.0f};\n  for (int Lidx3_0_0 = 0; Lidx3_0_0 < 4; Lidx3_0_0++) {\n    float val4 = (*(((float*)(val2))+Lidx3_0_0));\n    for (int Lidx3_0_1 = 0; Lidx3_0_1 < 4; Lidx3_0_1++) {\n      int alu1 = (Lidx3_0_1<<2);\n      *((float4*)((buf1+0))) = cast0;\n      *((float4*)((buf1+4))) = cast0;\n      for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n        for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {\n          int alu4 = (Lidx1+Lidx3_0_1);\n          _Bool alu5 = (0<alu4);\n          _Bool alu6 = (alu4<5);\n          _Bool alu7 = (alu5&alu6);\n          for (int Lidx2 = 0; Lidx2 < 3; Lidx2++) {\n            int alu8 = ((Lidx1<<2)+alu1+Lidx2+(Lidx0<<4));\n            _Bool alu9 = ((0<Lidx2)&alu5&alu6);\n            float val5 = (alu9?*(((float*)(val0))+(alu8+-5)):0.0f);\n            float val6 = (alu7?*(((float*)(val0))+(alu8+-4)):0.0f);\n            float val7 = (alu7?*(((float*)(val0))+(alu8+-3)):0.0f);\n            _Bool alu10 = (alu5&(Lidx2<2)&alu6);\n            float val8 = (alu10?*(((float*)(val0))+(alu8+-2)):0.0f);\n            float val9 = (*(((float*)(val1))+((Lidx1*3)+Lidx2+(Lidx0*9)+(Lidx3_0_0*27))));\n            float val10 = (alu9?*(((float*)(val0))+(alu8+43)):0.0f);\n            float val11 = (alu7?*(((float*)(val0))+(alu8+44)):0.0f);\n            float val12 = (alu7?*(((float*)(val0))+(alu8+45)):0.0f);\n            float val13 = (alu10?*(((float*)(val0))+(alu8+46)):0.0f);\n            float4 cast1 = (float4){val9,val9,val9,val9};\n            *((float4*)((buf1+0))) = __builtin_elementwise_fma((float4){val5,val6,val7,val8}, cast1, (*((float4*)((buf1+0)))));\n            *((float4*)((buf1+4))) = __builtin_elementwise_fma((float4){val10,val11,val12,val13}, cast1, (*((float4*)((buf1+4)))));\n          }\n        }\n      }\n      float2 val14 = (*((float2*)((buf0+0))));\n      float4 val15 = (*((float4*)((buf1+0))));\n      int alu16 = ((Lidx3_0_0<<4)+alu1);\n      float4 val16 = (*((float4*)((((float*)(val3))+alu16))));\n      float4 val17 = (*((float4*)((buf1+4))));\n      float4 val18 = (*((float4*)((((float*)(val3))+(alu16+64)))));\n      float alu17 = (val15[3]+val4);\n      float alu18 = ((0.0f<alu17)?alu17:0.0f);\n      float alu19 = (val15[2]+val4);\n      float alu20 = ((0.0f<alu19)?alu19:0.0f);\n      float alu21 = (val15[1]+val4);\n      float alu22 = ((0.0f<alu21)?alu21:0.0f);\n      float alu23 = (val15[0]+val4);\n      float alu24 = ((0.0f<alu23)?alu23:0.0f);\n      float alu25 = (val17[3]+val4);\n      float alu26 = ((0.0f<alu25)?alu25:0.0f);\n      float alu27 = (val17[2]+val4);\n      float alu28 = ((0.0f<alu27)?alu27:0.0f);\n      float alu29 = (val17[1]+val4);\n      float alu30 = ((0.0f<alu29)?alu29:0.0f);\n      float alu31 = (val17[0]+val4);\n      float alu32 = ((0.0f<alu31)?alu31:0.0f);\n      *((float2*)((buf0+0))) = (float2){(val14[0]+__builtin_fmaf(alu18,val16[3],__builtin_fmaf(alu20,val16[2],__builtin_fmaf(alu22,val16[1],(alu24*val16[0]))))),(val14[1]+__builtin_fmaf(alu26,val18[3],__builtin_fmaf(alu28,val18[2],__builtin_fmaf(alu30,val18[1],(alu32*val18[0])))))};\n    }\n  }\n  unsigned long val19 = (*(((unsigned long*)(args_40))+0));\n  float2 val20 = (*((float2*)((buf0+0))));\n  *(((float*)(val19))+0) = ((val20[0]+val20[1])*0.5f);\n}\n"
360 Ops.BINARY dtypes.u8 [] b"typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float4 tolk_lanes_fma(float4 a, float4 b, float4 c) { return (float4){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_3_3_3_4_4_2_4(unsigned char* restrict args_40) {\n  float buf0[2];\n  float buf1[8];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val1 = (*(((unsigned long*)(args_40))+2));\n  unsigned long val2 = (*(((unsigned long*)(args_40))+3));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+4));\n  float4 cast0 = (float4){0.0f,0.0f,0.0f,0.0f};\n  *((float2*)((buf0+0))) = (float2){0.0f,0.0f};\n  for (int Lidx3_0_0 = 0; Lidx3_0_0 < 4; Lidx3_0_0++) {\n    float val4 = (*(((float*)(val2))+Lidx3_0_0));\n    for (int Lidx3_0_1 = 0; Lidx3_0_1 < 4; Lidx3_0_1++) {\n      int alu1 = (Lidx3_0_1<<2);\n      *((float4*)((buf1+0))) = cast0;\n      *((float4*)((buf1+4))) = cast0;\n      for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n        for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {\n          int alu4 = (Lidx1+Lidx3_0_1);\n          _Bool alu5 = (0<alu4);\n          _Bool alu6 = (alu4<5);\n          _Bool alu7 = (alu5&alu6);\n          for (int Lidx2 = 0; Lidx2 < 3; Lidx2++) {\n            int alu8 = ((Lidx1<<2)+alu1+Lidx2+(Lidx0<<4));\n            _Bool alu9 = ((0<Lidx2)&alu5&alu6);\n            float val5 = (alu9?*(((float*)(val0))+(alu8+-5)):0.0f);\n            float val6 = (alu7?*(((float*)(val0))+(alu8+-4)):0.0f);\n            float val7 = (alu7?*(((float*)(val0))+(alu8+-3)):0.0f);\n            _Bool alu10 = (alu5&(Lidx2<2)&alu6);\n            float val8 = (alu10?*(((float*)(val0))+(alu8+-2)):0.0f);\n            float val9 = (*(((float*)(val1))+((Lidx1*3)+Lidx2+(Lidx0*9)+(Lidx3_0_0*27))));\n            float val10 = (alu9?*(((float*)(val0))+(alu8+43)):0.0f);\n            float val11 = (alu7?*(((float*)(val0))+(alu8+44)):0.0f);\n            float val12 = (alu7?*(((float*)(val0))+(alu8+45)):0.0f);\n            float val13 = (alu10?*(((float*)(val0))+(alu8+46)):0.0f);\n            float4 cast1 = (float4){val9,val9,val9,val9};\n            *((float4*)((buf1+0))) = __builtin_elementwise_fma((float4){val5,val6,val7,val8}, cast1, (*((float4*)((buf1+0)))));\n            *((float4*)((buf1+4))) = __builtin_elementwise_fma((float4){val10,val11,val12,val13}, cast1, (*((float4*)((buf1+4)))));\n          }\n        }\n      }\n      float2 val14 = (*((float2*)((buf0+0))));\n      float4 val15 = (*((float4*)((buf1+0))));\n      int alu16 = ((Lidx3_0_0<<4)+alu1);\n      float4 val16 = (*((float4*)((((float*)(val3))+alu16))));\n      float4 val17 = (*((float4*)((buf1+4))));\n      float4 val18 = (*((float4*)((((float*)(val3))+(alu16+64)))));\n      float alu17 = (val15[3]+val4);\n      float alu18 = ((0.0f<alu17)?alu17:0.0f);\n      float alu19 = (val15[2]+val4);\n      float alu20 = ((0.0f<alu19)?alu19:0.0f);\n      float alu21 = (val15[1]+val4);\n      float alu22 = ((0.0f<alu21)?alu21:0.0f);\n      float alu23 = (val15[0]+val4);\n      float alu24 = ((0.0f<alu23)?alu23:0.0f);\n      float alu25 = (val17[3]+val4);\n      float alu26 = ((0.0f<alu25)?alu25:0.0f);\n      float alu27 = (val17[2]+val4);\n      float alu28 = ((0.0f<alu27)?alu27:0.0f);\n      float alu29 = (val17[1]+val4);\n      float alu30 = ((0.0f<alu29)?alu29:0.0f);\n      float alu31 = (val17[0]+val4);\n      float alu32 = ((0.0f<alu31)?alu31:0.0f);\n      *((float2*)((buf0+0))) = (float2){(val14[0]+__builtin_fmaf(alu18,val16[3],__builtin_fmaf(alu20,val16[2],__builtin_fmaf(alu22,val16[1],(alu24*val16[0]))))),(val14[1]+__builtin_fmaf(alu26,val18[3],__builtin_fmaf(alu28,val18[2],__builtin_fmaf(alu30,val18[1],(alu32*val18[0])))))};\n    }\n  }\n  unsigned long val19 = (*(((unsigned long*)(args_40))+0));\n  float2 val20 = (*((float2*)((buf0+0))));\n  *(((float*)(val19))+0) = ((val20[0]+val20[1])*0.5f);\n}\n"
361 Ops.PARAM dtypes.f32 [32] ParamArg(slot=0, dtype=dtypes.f32)
362 Ops.PARAM dtypes.f32 [225] ParamArg(slot=2, dtype=dtypes.f32)
363 Ops.PARAM dtypes.f32 [17] ParamArg(slot=3, dtype=dtypes.f32)
364 Ops.PARAM dtypes.f32 [280] ParamArg(slot=4, dtype=dtypes.f32)
365 Ops.PROGRAM dtypes.void [357, 358, 359, 360] ProgramInfo(params=(%361, %139, %362, %363, %364), globals=(0, 1, 2, 3, 4), outs=(0,), ins=(1, 2, 3, 4), target=Target(device="CPU", arch="x86_64,x86-64"))
366 Ops.EXTERN dtypes.f32 [32] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
367 Ops.EXTERN dtypes.f32 [225] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
368 Ops.EXTERN dtypes.f32 [17] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
369 Ops.PARAM dtypes.f32 [280] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
370 Ops.CALL dtypes.void [365, 366, 147, 367, 368, 369] CallInfo()
371 Ops.LINEAR dtypes.void [149, 370]

