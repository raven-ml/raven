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
158 Ops.INDEX dtypes.f32 [157, 6]
159 Ops.CONST dtypes.weakfloat [] 0.0
160 Ops.CAST dtypes.f32 [159] dtypes.f32
161 Ops.STORE dtypes.void [158, 160]
162 Ops.INDEX dtypes.f32 [157, 33]
163 Ops.STORE dtypes.void [162, 160]
164 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 3, 0, 0)
165 Ops.AFTER dtypes.i32 [18, 164]
166 Ops.RANGE dtypes.i32 [165] (AxisType.WEAK, 3, 0, 1)
167 Ops.AFTER dtypes.f32 [157, 161, 163, 164, 166]
168 Ops.INDEX dtypes.f32 [167, 6]
169 Ops.LOAD dtypes.f32 [168]
170 Ops.BUFFER dtypes.f32 [81] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
171 Ops.AFTER dtypes.f32 [170, 166, 164]
172 Ops.INDEX dtypes.f32 [171, 6]
173 Ops.STORE dtypes.void [172, 160]
174 Ops.INDEX dtypes.f32 [171, 33]
175 Ops.STORE dtypes.void [174, 160]
176 Ops.INDEX dtypes.f32 [171, 11]
177 Ops.STORE dtypes.void [176, 160]
178 Ops.INDEX dtypes.f32 [171, 41]
179 Ops.STORE dtypes.void [178, 160]
180 Ops.INDEX dtypes.f32 [171, 18]
181 Ops.STORE dtypes.void [180, 160]
182 Ops.INDEX dtypes.f32 [171, 22]
183 Ops.STORE dtypes.void [182, 160]
184 Ops.INDEX dtypes.f32 [171, 46]
185 Ops.STORE dtypes.void [184, 160]
186 Ops.CONST dtypes.weakint [] 7
187 Ops.CAST dtypes.i32 [186] dtypes.i32
188 Ops.INDEX dtypes.f32 [171, 187]
189 Ops.STORE dtypes.void [188, 160]
190 Ops.AFTER dtypes.i32 [41, 166]
191 Ops.RANGE dtypes.i32 [190] (AxisType.WEAK, 0)
192 Ops.AFTER dtypes.i32 [41, 191]
193 Ops.RANGE dtypes.i32 [192] (AxisType.WEAK, 1)
194 Ops.AFTER dtypes.i32 [41, 193]
195 Ops.RANGE dtypes.i32 [194] (AxisType.WEAK, 2)
196 Ops.AFTER dtypes.f32 [170, 173, 175, 177, 179, 181, 183, 185, 189, 191, 193, 195]
197 Ops.INDEX dtypes.f32 [196, 6]
198 Ops.INDEX dtypes.u64 [152, 33]
199 Ops.LOAD dtypes.u64 [198]
200 Ops.REFPARAM dtypes.f32 [1, 199] ParamArg(slot=1, dtype=dtypes.f32)
201 Ops.SHL dtypes.i32 [193, 11]
202 Ops.SHL dtypes.i32 [166, 11]
203 Ops.ADD dtypes.i32 [201, 202]
204 Ops.ADD dtypes.i32 [203, 195]
205 Ops.SHL dtypes.i32 [191, 18]
206 Ops.ADD dtypes.i32 [204, 205]
207 Ops.CONST dtypes.weakint [] -5
208 Ops.CAST dtypes.i32 [207] dtypes.i32
209 Ops.ADD dtypes.i32 [206, 208]
210 Ops.INDEX dtypes.f32 [200, 209]
211 Ops.CMPLT dtypes.bool [6, 195]
212 Ops.ADD dtypes.i32 [193, 166]
213 Ops.CMPLT dtypes.bool [6, 212]
214 Ops.AND dtypes.bool [211, 213]
215 Ops.CMPLT dtypes.bool [212, 22]
216 Ops.AND dtypes.bool [214, 215]
217 Ops.LOAD dtypes.f32 [210, 160, 216]
218 Ops.CONST dtypes.weakint [] -4
219 Ops.CAST dtypes.i32 [218] dtypes.i32
220 Ops.ADD dtypes.i32 [206, 219]
221 Ops.INDEX dtypes.f32 [200, 220]
222 Ops.AND dtypes.bool [213, 215]
223 Ops.LOAD dtypes.f32 [221, 160, 222]
224 Ops.CONST dtypes.weakint [] -3
225 Ops.CAST dtypes.i32 [224] dtypes.i32
226 Ops.ADD dtypes.i32 [206, 225]
227 Ops.INDEX dtypes.f32 [200, 226]
228 Ops.LOAD dtypes.f32 [227, 160, 222]
229 Ops.CONST dtypes.weakint [] -2
230 Ops.CAST dtypes.i32 [229] dtypes.i32
231 Ops.ADD dtypes.i32 [206, 230]
232 Ops.INDEX dtypes.f32 [200, 231]
233 Ops.CMPLT dtypes.bool [195, 11]
234 Ops.AND dtypes.bool [213, 233]
235 Ops.AND dtypes.bool [234, 215]
236 Ops.LOAD dtypes.f32 [232, 160, 235]
237 Ops.STACK dtypes.f32 [217, 223, 228, 236]
238 Ops.CONST dtypes.weakint [] 108
239 Ops.INDEX dtypes.u64 [152, 11]
240 Ops.LOAD dtypes.u64 [239]
241 Ops.REFPARAM dtypes.f32 [238, 240] ParamArg(slot=2, dtype=dtypes.f32)
242 Ops.MUL dtypes.i32 [193, 41]
243 Ops.ADD dtypes.i32 [242, 195]
244 Ops.MUL dtypes.i32 [191, 51]
245 Ops.ADD dtypes.i32 [243, 244]
246 Ops.MUL dtypes.i32 [164, 91]
247 Ops.ADD dtypes.i32 [245, 246]
248 Ops.INDEX dtypes.f32 [241, 247]
249 Ops.LOAD dtypes.f32 [248]
250 Ops.STACK dtypes.f32 [249, 249, 249, 249]
251 Ops.LOAD dtypes.f32 [197]
252 Ops.INDEX dtypes.f32 [196, 33]
253 Ops.LOAD dtypes.f32 [252]
254 Ops.INDEX dtypes.f32 [196, 11]
255 Ops.LOAD dtypes.f32 [254]
256 Ops.INDEX dtypes.f32 [196, 41]
257 Ops.LOAD dtypes.f32 [256]
258 Ops.STACK dtypes.f32 [251, 253, 255, 257]
259 Ops.MULACC dtypes.f32 [237, 250, 258]
260 Ops.INDEX dtypes.f32 [259, 6]
261 Ops.STORE dtypes.void [197, 260]
262 Ops.INDEX dtypes.f32 [259, 33]
263 Ops.STORE dtypes.void [252, 262]
264 Ops.INDEX dtypes.f32 [259, 11]
265 Ops.STORE dtypes.void [254, 264]
266 Ops.INDEX dtypes.f32 [259, 41]
267 Ops.STORE dtypes.void [256, 266]
268 Ops.INDEX dtypes.f32 [196, 18]
269 Ops.CONST dtypes.weakint [] 43
270 Ops.CAST dtypes.i32 [269] dtypes.i32
271 Ops.ADD dtypes.i32 [206, 270]
272 Ops.INDEX dtypes.f32 [200, 271]
273 Ops.LOAD dtypes.f32 [272, 160, 216]
274 Ops.CONST dtypes.weakint [] 44
275 Ops.CAST dtypes.i32 [274] dtypes.i32
276 Ops.ADD dtypes.i32 [206, 275]
277 Ops.INDEX dtypes.f32 [200, 276]
278 Ops.LOAD dtypes.f32 [277, 160, 222]
279 Ops.ADD dtypes.i32 [206, 125]
280 Ops.INDEX dtypes.f32 [200, 279]
281 Ops.LOAD dtypes.f32 [280, 160, 222]
282 Ops.CONST dtypes.weakint [] 46
283 Ops.CAST dtypes.i32 [282] dtypes.i32
284 Ops.ADD dtypes.i32 [206, 283]
285 Ops.INDEX dtypes.f32 [200, 284]
286 Ops.LOAD dtypes.f32 [285, 160, 235]
287 Ops.STACK dtypes.f32 [273, 278, 281, 286]
288 Ops.LOAD dtypes.f32 [268]
289 Ops.INDEX dtypes.f32 [196, 22]
290 Ops.LOAD dtypes.f32 [289]
291 Ops.INDEX dtypes.f32 [196, 46]
292 Ops.LOAD dtypes.f32 [291]
293 Ops.INDEX dtypes.f32 [196, 187]
294 Ops.LOAD dtypes.f32 [293]
295 Ops.STACK dtypes.f32 [288, 290, 292, 294]
296 Ops.MULACC dtypes.f32 [287, 250, 295]
297 Ops.INDEX dtypes.f32 [296, 6]
298 Ops.STORE dtypes.void [268, 297]
299 Ops.INDEX dtypes.f32 [296, 33]
300 Ops.STORE dtypes.void [289, 299]
301 Ops.INDEX dtypes.f32 [296, 11]
302 Ops.STORE dtypes.void [291, 301]
303 Ops.INDEX dtypes.f32 [296, 41]
304 Ops.STORE dtypes.void [293, 303]
305 Ops.AFTER dtypes.void [0, 261, 263, 265, 267, 298, 300, 302, 304]
306 Ops.END dtypes.void [305, 195]
307 Ops.END dtypes.void [306, 193]
308 Ops.END dtypes.void [307, 191]
309 Ops.AFTER dtypes.f32 [170, 308]
310 Ops.INDEX dtypes.f32 [309, 41]
311 Ops.LOAD dtypes.f32 [310]
312 Ops.INDEX dtypes.u64 [152, 41]
313 Ops.LOAD dtypes.u64 [312]
314 Ops.REFPARAM dtypes.f32 [17, 313] ParamArg(slot=3, dtype=dtypes.f32)
315 Ops.INDEX dtypes.f32 [314, 164]
316 Ops.LOAD dtypes.f32 [315]
317 Ops.ADD dtypes.f32 [311, 316]
318 Ops.CMPLT dtypes.bool [160, 317]
319 Ops.WHERE dtypes.f32 [318, 317, 160]
320 Ops.CONST dtypes.weakint [] 128
321 Ops.INDEX dtypes.u64 [152, 18]
322 Ops.LOAD dtypes.u64 [321]
323 Ops.REFPARAM dtypes.f32 [320, 322] ParamArg(slot=4, dtype=dtypes.f32)
324 Ops.SHL dtypes.i32 [164, 18]
325 Ops.ADD dtypes.i32 [324, 202]
326 Ops.SHRINK dtypes.f32 [323, 325, 18]
327 Ops.LOAD dtypes.f32 [326]
328 Ops.INDEX dtypes.f32 [327, 41]
329 Ops.INDEX dtypes.f32 [309, 11]
330 Ops.LOAD dtypes.f32 [329]
331 Ops.ADD dtypes.f32 [330, 316]
332 Ops.CMPLT dtypes.bool [160, 331]
333 Ops.WHERE dtypes.f32 [332, 331, 160]
334 Ops.INDEX dtypes.f32 [327, 11]
335 Ops.INDEX dtypes.f32 [309, 33]
336 Ops.LOAD dtypes.f32 [335]
337 Ops.ADD dtypes.f32 [336, 316]
338 Ops.CMPLT dtypes.bool [160, 337]
339 Ops.WHERE dtypes.f32 [338, 337, 160]
340 Ops.INDEX dtypes.f32 [327, 33]
341 Ops.INDEX dtypes.f32 [309, 6]
342 Ops.LOAD dtypes.f32 [341]
343 Ops.ADD dtypes.f32 [342, 316]
344 Ops.CMPLT dtypes.bool [160, 343]
345 Ops.WHERE dtypes.f32 [344, 343, 160]
346 Ops.INDEX dtypes.f32 [327, 6]
347 Ops.MUL dtypes.f32 [345, 346]
348 Ops.MULACC dtypes.f32 [339, 340, 347]
349 Ops.MULACC dtypes.f32 [333, 334, 348]
350 Ops.MULACC dtypes.f32 [319, 328, 349]
351 Ops.ADD dtypes.f32 [169, 350]
352 Ops.STORE dtypes.void [168, 351]
353 Ops.INDEX dtypes.f32 [167, 33]
354 Ops.LOAD dtypes.f32 [353]
355 Ops.INDEX dtypes.f32 [309, 187]
356 Ops.LOAD dtypes.f32 [355]
357 Ops.ADD dtypes.f32 [356, 316]
358 Ops.CMPLT dtypes.bool [160, 357]
359 Ops.WHERE dtypes.f32 [358, 357, 160]
360 Ops.CONST dtypes.weakint [] 64
361 Ops.CAST dtypes.i32 [360] dtypes.i32
362 Ops.ADD dtypes.i32 [325, 361]
363 Ops.SHRINK dtypes.f32 [323, 362, 18]
364 Ops.LOAD dtypes.f32 [363]
365 Ops.INDEX dtypes.f32 [364, 41]
366 Ops.INDEX dtypes.f32 [309, 46]
367 Ops.LOAD dtypes.f32 [366]
368 Ops.ADD dtypes.f32 [367, 316]
369 Ops.CMPLT dtypes.bool [160, 368]
370 Ops.WHERE dtypes.f32 [369, 368, 160]
371 Ops.INDEX dtypes.f32 [364, 11]
372 Ops.INDEX dtypes.f32 [309, 22]
373 Ops.LOAD dtypes.f32 [372]
374 Ops.ADD dtypes.f32 [373, 316]
375 Ops.CMPLT dtypes.bool [160, 374]
376 Ops.WHERE dtypes.f32 [375, 374, 160]
377 Ops.INDEX dtypes.f32 [364, 33]
378 Ops.INDEX dtypes.f32 [309, 18]
379 Ops.LOAD dtypes.f32 [378]
380 Ops.ADD dtypes.f32 [379, 316]
381 Ops.CMPLT dtypes.bool [160, 380]
382 Ops.WHERE dtypes.f32 [381, 380, 160]
383 Ops.INDEX dtypes.f32 [364, 6]
384 Ops.MUL dtypes.f32 [382, 383]
385 Ops.MULACC dtypes.f32 [376, 377, 384]
386 Ops.MULACC dtypes.f32 [370, 371, 385]
387 Ops.MULACC dtypes.f32 [359, 365, 386]
388 Ops.ADD dtypes.f32 [354, 387]
389 Ops.STORE dtypes.void [353, 388]
390 Ops.AFTER dtypes.void [0, 352, 389]
391 Ops.END dtypes.void [390, 166]
392 Ops.END dtypes.void [391, 164]
393 Ops.AFTER dtypes.f32 [157, 392]
394 Ops.INDEX dtypes.f32 [393, 6]
395 Ops.LOAD dtypes.f32 [394]
396 Ops.INDEX dtypes.f32 [393, 33]
397 Ops.LOAD dtypes.f32 [396]
398 Ops.ADD dtypes.f32 [395, 397]
399 Ops.CONST dtypes.weakfloat [] 0.5
400 Ops.CAST dtypes.f32 [399] dtypes.f32
401 Ops.MUL dtypes.f32 [398, 400]
402 Ops.STORE dtypes.void [156, 401]
403 Ops.SINK dtypes.void [402] KernelInfo(name="r_3_3_3_4_4_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=6, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=5, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=10722, lds=16084, mem=1348), optimized=True)
404 Ops.LINEAR dtypes.void [150, 151, 10, 157, 81, 170, 32, 152, 33, 198, 199, 11, 239, 240, 40, 41, 312, 313, 17, 18, 321, 322, 5, 6, 0, 158, 159, 160, 162, 21, 22, 45, 46, 186, 187, 1, 200, 207, 208, 218, 219, 224, 225, 229, 230, 238, 241, 50, 51, 90, 91, 269, 270, 274, 275, 124, 125, 282, 283, 314, 320, 323, 360, 361, 161, 163, 164, 315, 316, 165, 246, 324, 166, 171, 172, 174, 176, 178, 180, 182, 184, 188, 190, 202, 173, 175, 177, 179, 181, 183, 185, 189, 191, 192, 205, 244, 193, 194, 201, 203, 212, 213, 215, 222, 242, 195, 204, 206, 209, 210, 211, 214, 216, 217, 220, 221, 223, 226, 227, 228, 231, 232, 233, 234, 235, 236, 243, 245, 247, 248, 249, 196, 197, 251, 252, 253, 254, 255, 256, 257, 271, 272, 273, 276, 277, 278, 279, 280, 281, 284, 285, 286, 268, 288, 289, 290, 291, 292, 293, 294, 237, 250, 258, 259, 260, 262, 264, 266, 287, 295, 296, 297, 299, 301, 303, 261, 263, 265, 267, 298, 300, 302, 304, 305, 306, 307, 308, 167, 168, 169, 309, 310, 311, 325, 326, 327, 329, 330, 335, 336, 341, 342, 353, 354, 355, 356, 362, 363, 364, 366, 367, 372, 373, 378, 379, 317, 318, 319, 328, 331, 332, 333, 334, 337, 338, 339, 340, 343, 344, 345, 346, 347, 348, 349, 350, 351, 357, 358, 359, 365, 368, 369, 370, 371, 374, 375, 376, 377, 380, 381, 382, 383, 384, 385, 386, 387, 388, 352, 389, 390, 391, 392, 153, 154, 393, 394, 395, 396, 397, 155, 156, 398, 399, 400, 401, 402, 403]
405 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float4 tolk_lanes_fma(float4 a, float4 b, float4 c) { return (float4){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_3_3_3_4_4_2_4(unsigned char* restrict args_40) {\n  float buf0[2];\n  float buf1[8];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val1 = (*(((unsigned long*)(args_40))+2));\n  unsigned long val2 = (*(((unsigned long*)(args_40))+3));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+4));\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx3_0_0 = 0; Lidx3_0_0 < 4; Lidx3_0_0++) {\n    float val4 = (*(((float*)(val2))+Lidx3_0_0));\n    for (int Lidx3_0_1 = 0; Lidx3_0_1 < 4; Lidx3_0_1++) {\n      int alu2 = (Lidx3_0_1<<2);\n      *(buf1+0) = 0.0f;\n      *(buf1+1) = 0.0f;\n      *(buf1+2) = 0.0f;\n      *(buf1+3) = 0.0f;\n      *(buf1+4) = 0.0f;\n      *(buf1+5) = 0.0f;\n      *(buf1+6) = 0.0f;\n      *(buf1+7) = 0.0f;\n      for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n        for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {\n          int alu11 = (Lidx1+Lidx3_0_1);\n          _Bool alu12 = (0<alu11);\n          _Bool alu13 = (alu11<5);\n          _Bool alu14 = (alu12&alu13);\n          for (int Lidx2 = 0; Lidx2 < 3; Lidx2++) {\n            int alu15 = ((Lidx1<<2)+alu2+Lidx2+(Lidx0<<4));\n            _Bool alu16 = ((0<Lidx2)&alu12&alu13);\n            float val5 = (alu16?*(((float*)(val0))+(alu15+-5)):0.0f);\n            float val6 = (alu14?*(((float*)(val0))+(alu15+-4)):0.0f);\n            float val7 = (alu14?*(((float*)(val0))+(alu15+-3)):0.0f);\n            _Bool alu17 = (alu12&(Lidx2<2)&alu13);\n            float val8 = (alu17?*(((float*)(val0))+(alu15+-2)):0.0f);\n            float val9 = (*(((float*)(val1))+((Lidx1*3)+Lidx2+(Lidx0*9)+(Lidx3_0_0*27))));\n            float val10 = (alu16?*(((float*)(val0))+(alu15+43)):0.0f);\n            float val11 = (alu14?*(((float*)(val0))+(alu15+44)):0.0f);\n            float val12 = (alu14?*(((float*)(val0))+(alu15+45)):0.0f);\n            float val13 = (alu17?*(((float*)(val0))+(alu15+46)):0.0f);\n            float4 cast0 = (float4){val9,val9,val9,val9};\n            float4 alu18 = __builtin_elementwise_fma((float4){val5,val6,val7,val8}, cast0, (float4){(*(buf1+0)),(*(buf1+1)),(*(buf1+2)),(*(buf1+3))});\n            float4 alu19 = __builtin_elementwise_fma((float4){val10,val11,val12,val13}, cast0, (float4){(*(buf1+4)),(*(buf1+5)),(*(buf1+6)),(*(buf1+7))});\n            *(buf1+0) = alu18[0];\n            *(buf1+1) = alu18[1];\n            *(buf1+2) = alu18[2];\n            *(buf1+3) = alu18[3];\n            *(buf1+4) = alu19[0];\n            *(buf1+5) = alu19[1];\n            *(buf1+6) = alu19[2];\n            *(buf1+7) = alu19[3];\n          }\n        }\n      }\n      int alu31 = ((Lidx3_0_0<<4)+alu2);\n      float4 val14 = (*((float4*)((((float*)(val3))+alu31))));\n      float4 val15 = (*((float4*)((((float*)(val3))+(alu31+64)))));\n      float alu32 = ((*(buf1+3))+val4);\n      float alu33 = ((0.0f<alu32)?alu32:0.0f);\n      float alu34 = ((*(buf1+2))+val4);\n      float alu35 = ((0.0f<alu34)?alu34:0.0f);\n      float alu36 = ((*(buf1+1))+val4);\n      float alu37 = ((0.0f<alu36)?alu36:0.0f);\n      float alu38 = ((*(buf1+0))+val4);\n      float alu39 = ((0.0f<alu38)?alu38:0.0f);\n      float alu40 = ((*(buf1+7))+val4);\n      float alu41 = ((0.0f<alu40)?alu40:0.0f);\n      float alu42 = ((*(buf1+6))+val4);\n      float alu43 = ((0.0f<alu42)?alu42:0.0f);\n      float alu44 = ((*(buf1+5))+val4);\n      float alu45 = ((0.0f<alu44)?alu44:0.0f);\n      float alu46 = ((*(buf1+4))+val4);\n      float alu47 = ((0.0f<alu46)?alu46:0.0f);\n      *(buf0+0) = ((*(buf0+0))+__builtin_fmaf(alu33,val14[3],__builtin_fmaf(alu35,val14[2],__builtin_fmaf(alu37,val14[1],(alu39*val14[0])))));\n      *(buf0+1) = ((*(buf0+1))+__builtin_fmaf(alu41,val15[3],__builtin_fmaf(alu43,val15[2],__builtin_fmaf(alu45,val15[1],(alu47*val15[0])))));\n    }\n  }\n  unsigned long val16 = (*(((unsigned long*)(args_40))+0));\n  *(((float*)(val16))+0) = (((*(buf0+0))+(*(buf0+1)))*0.5f);\n}\n"
406 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float4 tolk_lanes_fma(float4 a, float4 b, float4 c) { return (float4){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_3_3_3_4_4_2_4(unsigned char* restrict args_40) {\n  float buf0[2];\n  float buf1[8];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val1 = (*(((unsigned long*)(args_40))+2));\n  unsigned long val2 = (*(((unsigned long*)(args_40))+3));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+4));\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx3_0_0 = 0; Lidx3_0_0 < 4; Lidx3_0_0++) {\n    float val4 = (*(((float*)(val2))+Lidx3_0_0));\n    for (int Lidx3_0_1 = 0; Lidx3_0_1 < 4; Lidx3_0_1++) {\n      int alu2 = (Lidx3_0_1<<2);\n      *(buf1+0) = 0.0f;\n      *(buf1+1) = 0.0f;\n      *(buf1+2) = 0.0f;\n      *(buf1+3) = 0.0f;\n      *(buf1+4) = 0.0f;\n      *(buf1+5) = 0.0f;\n      *(buf1+6) = 0.0f;\n      *(buf1+7) = 0.0f;\n      for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n        for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {\n          int alu11 = (Lidx1+Lidx3_0_1);\n          _Bool alu12 = (0<alu11);\n          _Bool alu13 = (alu11<5);\n          _Bool alu14 = (alu12&alu13);\n          for (int Lidx2 = 0; Lidx2 < 3; Lidx2++) {\n            int alu15 = ((Lidx1<<2)+alu2+Lidx2+(Lidx0<<4));\n            _Bool alu16 = ((0<Lidx2)&alu12&alu13);\n            float val5 = (alu16?*(((float*)(val0))+(alu15+-5)):0.0f);\n            float val6 = (alu14?*(((float*)(val0))+(alu15+-4)):0.0f);\n            float val7 = (alu14?*(((float*)(val0))+(alu15+-3)):0.0f);\n            _Bool alu17 = (alu12&(Lidx2<2)&alu13);\n            float val8 = (alu17?*(((float*)(val0))+(alu15+-2)):0.0f);\n            float val9 = (*(((float*)(val1))+((Lidx1*3)+Lidx2+(Lidx0*9)+(Lidx3_0_0*27))));\n            float val10 = (alu16?*(((float*)(val0))+(alu15+43)):0.0f);\n            float val11 = (alu14?*(((float*)(val0))+(alu15+44)):0.0f);\n            float val12 = (alu14?*(((float*)(val0))+(alu15+45)):0.0f);\n            float val13 = (alu17?*(((float*)(val0))+(alu15+46)):0.0f);\n            float4 cast0 = (float4){val9,val9,val9,val9};\n            float4 alu18 = __builtin_elementwise_fma((float4){val5,val6,val7,val8}, cast0, (float4){(*(buf1+0)),(*(buf1+1)),(*(buf1+2)),(*(buf1+3))});\n            float4 alu19 = __builtin_elementwise_fma((float4){val10,val11,val12,val13}, cast0, (float4){(*(buf1+4)),(*(buf1+5)),(*(buf1+6)),(*(buf1+7))});\n            *(buf1+0) = alu18[0];\n            *(buf1+1) = alu18[1];\n            *(buf1+2) = alu18[2];\n            *(buf1+3) = alu18[3];\n            *(buf1+4) = alu19[0];\n            *(buf1+5) = alu19[1];\n            *(buf1+6) = alu19[2];\n            *(buf1+7) = alu19[3];\n          }\n        }\n      }\n      int alu31 = ((Lidx3_0_0<<4)+alu2);\n      float4 val14 = (*((float4*)((((float*)(val3))+alu31))));\n      float4 val15 = (*((float4*)((((float*)(val3))+(alu31+64)))));\n      float alu32 = ((*(buf1+3))+val4);\n      float alu33 = ((0.0f<alu32)?alu32:0.0f);\n      float alu34 = ((*(buf1+2))+val4);\n      float alu35 = ((0.0f<alu34)?alu34:0.0f);\n      float alu36 = ((*(buf1+1))+val4);\n      float alu37 = ((0.0f<alu36)?alu36:0.0f);\n      float alu38 = ((*(buf1+0))+val4);\n      float alu39 = ((0.0f<alu38)?alu38:0.0f);\n      float alu40 = ((*(buf1+7))+val4);\n      float alu41 = ((0.0f<alu40)?alu40:0.0f);\n      float alu42 = ((*(buf1+6))+val4);\n      float alu43 = ((0.0f<alu42)?alu42:0.0f);\n      float alu44 = ((*(buf1+5))+val4);\n      float alu45 = ((0.0f<alu44)?alu44:0.0f);\n      float alu46 = ((*(buf1+4))+val4);\n      float alu47 = ((0.0f<alu46)?alu46:0.0f);\n      *(buf0+0) = ((*(buf0+0))+__builtin_fmaf(alu33,val14[3],__builtin_fmaf(alu35,val14[2],__builtin_fmaf(alu37,val14[1],(alu39*val14[0])))));\n      *(buf0+1) = ((*(buf0+1))+__builtin_fmaf(alu41,val15[3],__builtin_fmaf(alu43,val15[2],__builtin_fmaf(alu45,val15[1],(alu47*val15[0])))));\n    }\n  }\n  unsigned long val16 = (*(((unsigned long*)(args_40))+0));\n  *(((float*)(val16))+0) = (((*(buf0+0))+(*(buf0+1)))*0.5f);\n}\n"
407 Ops.PARAM dtypes.f32 [32] ParamArg(slot=0, dtype=dtypes.f32)
408 Ops.PARAM dtypes.f32 [238] ParamArg(slot=2, dtype=dtypes.f32)
409 Ops.PARAM dtypes.f32 [17] ParamArg(slot=3, dtype=dtypes.f32)
410 Ops.PARAM dtypes.f32 [320] ParamArg(slot=4, dtype=dtypes.f32)
411 Ops.PROGRAM dtypes.void [403, 404, 405, 406] ProgramInfo(params=(%407, %139, %408, %409, %410), globals=(0, 1, 2, 3, 4), outs=(0,), ins=(1, 2, 3, 4), target=Target(device="CPU", arch="x86_64,x86-64"))
412 Ops.EXTERN dtypes.f32 [32] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
413 Ops.EXTERN dtypes.f32 [238] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
414 Ops.EXTERN dtypes.f32 [17] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
415 Ops.PARAM dtypes.f32 [320] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
416 Ops.CALL dtypes.void [411, 412, 147, 413, 414, 415] CallInfo()
417 Ops.LINEAR dtypes.void [149, 416]

