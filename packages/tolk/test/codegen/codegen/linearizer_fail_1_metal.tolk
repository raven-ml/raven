# tolk D25 D89 golden=1f7ccc826a92f457650eaf2cbfdf1e96
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.ALLOC dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 4
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CONST dtypes.weakint [] 32
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.ALLOC dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
19 Ops.SPECIAL dtypes.i32 [15] "lidx1"
20 Ops.SPECIAL dtypes.i32 [17] "lidx0"
21 Ops.AFTER dtypes.f32 [18, 19, 20, 3]
22 Ops.INDEX dtypes.f32 [21, 9]
23 Ops.STORE dtypes.void [22, 12]
24 Ops.CONST dtypes.weakint [] 2
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 0, 0, 0)
27 Ops.AFTER dtypes.f32 [18, 23, 26]
28 Ops.INDEX dtypes.f32 [27, 9]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CONST dtypes.weakint [] 163840
31 Ops.PARAM dtypes.f32 [30] ParamArg(slot=1, dtype=dtypes.f32)
32 Ops.CONST dtypes.weakint [] 5
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.SHL dtypes.i32 [19, 33]
35 Ops.CONST dtypes.weakint [] 1280
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.MUL dtypes.i32 [26, 36]
38 Ops.ADD dtypes.i32 [34, 37]
39 Ops.ADD dtypes.i32 [38, 20]
40 Ops.CONST dtypes.weakint [] 2560
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.MUL dtypes.i32 [3, 41]
43 Ops.ADD dtypes.i32 [39, 42]
44 Ops.CONST dtypes.weakint [] 1152
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.ADD dtypes.i32 [43, 45]
47 Ops.INDEX dtypes.f32 [31, 46]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
50 Ops.INDEX dtypes.f32 [49, 3]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.SUB dtypes.f32 [48, 51]
53 Ops.CONST dtypes.weakint [] 1024
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.ADD dtypes.i32 [43, 54]
56 Ops.INDEX dtypes.f32 [31, 55]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.SUB dtypes.f32 [57, 51]
59 Ops.CONST dtypes.weakint [] 896
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.ADD dtypes.i32 [43, 60]
62 Ops.INDEX dtypes.f32 [31, 61]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.SUB dtypes.f32 [63, 51]
65 Ops.CONST dtypes.weakint [] 768
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.ADD dtypes.i32 [43, 66]
68 Ops.INDEX dtypes.f32 [31, 67]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.SUB dtypes.f32 [69, 51]
71 Ops.CONST dtypes.weakint [] 640
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.ADD dtypes.i32 [43, 72]
74 Ops.INDEX dtypes.f32 [31, 73]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.SUB dtypes.f32 [75, 51]
77 Ops.CONST dtypes.weakint [] 512
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.ADD dtypes.i32 [43, 78]
80 Ops.INDEX dtypes.f32 [31, 79]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.SUB dtypes.f32 [81, 51]
83 Ops.CONST dtypes.weakint [] 384
84 Ops.CAST dtypes.i32 [83] dtypes.i32
85 Ops.ADD dtypes.i32 [43, 84]
86 Ops.INDEX dtypes.f32 [31, 85]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.SUB dtypes.f32 [87, 51]
89 Ops.CONST dtypes.weakint [] 256
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.ADD dtypes.i32 [43, 90]
92 Ops.INDEX dtypes.f32 [31, 91]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.SUB dtypes.f32 [93, 51]
95 Ops.CONST dtypes.weakint [] 128
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.ADD dtypes.i32 [43, 96]
98 Ops.INDEX dtypes.f32 [31, 97]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.SUB dtypes.f32 [99, 51]
101 Ops.INDEX dtypes.f32 [31, 43]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.SUB dtypes.f32 [102, 51]
104 Ops.MUL dtypes.f32 [103, 103]
105 Ops.MULACC dtypes.f32 [100, 100, 104]
106 Ops.MULACC dtypes.f32 [94, 94, 105]
107 Ops.MULACC dtypes.f32 [88, 88, 106]
108 Ops.MULACC dtypes.f32 [82, 82, 107]
109 Ops.MULACC dtypes.f32 [76, 76, 108]
110 Ops.MULACC dtypes.f32 [70, 70, 109]
111 Ops.MULACC dtypes.f32 [64, 64, 110]
112 Ops.MULACC dtypes.f32 [58, 58, 111]
113 Ops.MULACC dtypes.f32 [52, 52, 112]
114 Ops.ADD dtypes.f32 [29, 113]
115 Ops.STORE dtypes.void [28, 114]
116 Ops.END dtypes.void [115, 26]
117 Ops.AFTER dtypes.i32 [17, 116]
118 Ops.RANGE dtypes.i32 [117] (AxisType.WEAK, 102)
119 Ops.AFTER dtypes.i32 [15, 118]
120 Ops.RANGE dtypes.i32 [119] (AxisType.WEAK, 103)
121 Ops.AFTER dtypes.f32 [6, 13, 120, 118]
122 Ops.INDEX dtypes.f32 [121, 9]
123 Ops.LOAD dtypes.f32 [122]
124 Ops.ALLOC dtypes.f32 [95] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
125 Ops.ADD dtypes.i32 [34, 20]
126 Ops.INDEX dtypes.f32 [124, 125]
127 Ops.AFTER dtypes.f32 [18, 116]
128 Ops.INDEX dtypes.f32 [127, 9]
129 Ops.LOAD dtypes.f32 [128]
130 Ops.STORE dtypes.void [126, 129]
131 Ops.BARRIER dtypes.void [130]
132 Ops.AFTER dtypes.f32 [124, 131]
133 Ops.SHL dtypes.i32 [120, 33]
134 Ops.ADD dtypes.i32 [133, 118]
135 Ops.INDEX dtypes.f32 [132, 134]
136 Ops.LOAD dtypes.f32 [135]
137 Ops.ADD dtypes.f32 [123, 136]
138 Ops.STORE dtypes.void [122, 137]
139 Ops.END dtypes.void [138, 120]
140 Ops.END dtypes.void [139, 118]
141 Ops.AFTER dtypes.f32 [6, 140]
142 Ops.INDEX dtypes.f32 [141, 9]
143 Ops.LOAD dtypes.f32 [142]
144 Ops.CONST dtypes.weakfloat [] 0.0003906250058207661
145 Ops.CAST dtypes.f32 [144] dtypes.f32
146 Ops.MUL dtypes.f32 [143, 145]
147 Ops.CONST dtypes.weakfloat [] 9.999999747378752e-06
148 Ops.CAST dtypes.f32 [147] dtypes.f32
149 Ops.ADD dtypes.f32 [146, 148]
150 Ops.SQRT dtypes.f32 [149]
151 Ops.RECIP dtypes.f32 [150]
152 Ops.CMPEQ dtypes.bool [20, 9]
153 Ops.CMPEQ dtypes.bool [19, 9]
154 Ops.AND dtypes.bool [152, 153]
155 Ops.STORE dtypes.void [4, 151, 154]
156 Ops.SINK dtypes.void [155] KernelInfo(name="r_64_32_4_2_10", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(10, AxisType.UPCAST))), optimized=True)
157 Ops.CONST dtypes.weakint [] 24
158 Ops.PARAM dtypes.u8 [157] ParamArg(slot=0, dtype=dtypes.u8, name="args")
159 Ops.BITCAST dtypes.u64 [158] dtypes.u64
160 Ops.INDEX dtypes.u64 [159, 9]
161 Ops.LOAD dtypes.u64 [160]
162 Ops.REFPARAM dtypes.f32 [0, 161] ParamArg(slot=0, dtype=dtypes.f32)
163 Ops.INDEX dtypes.f32 [162, 3]
164 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
165 Ops.AFTER dtypes.f32 [164, 3]
166 Ops.INDEX dtypes.f32 [165, 9]
167 Ops.STORE dtypes.void [166, 12]
168 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
169 Ops.AFTER dtypes.f32 [168, 19, 20, 3]
170 Ops.INDEX dtypes.f32 [169, 9]
171 Ops.STORE dtypes.void [170, 12]
172 Ops.AFTER dtypes.f32 [168, 171, 26]
173 Ops.INDEX dtypes.f32 [172, 9]
174 Ops.LOAD dtypes.f32 [173]
175 Ops.CAST dtypes.i32 [5] dtypes.i32
176 Ops.INDEX dtypes.u64 [159, 175]
177 Ops.LOAD dtypes.u64 [176]
178 Ops.REFPARAM dtypes.f32 [30, 177] ParamArg(slot=1, dtype=dtypes.f32)
179 Ops.INDEX dtypes.f32 [178, 46]
180 Ops.LOAD dtypes.f32 [179]
181 Ops.INDEX dtypes.u64 [159, 25]
182 Ops.LOAD dtypes.u64 [181]
183 Ops.REFPARAM dtypes.f32 [0, 182] ParamArg(slot=2, dtype=dtypes.f32)
184 Ops.INDEX dtypes.f32 [183, 3]
185 Ops.LOAD dtypes.f32 [184]
186 Ops.SUB dtypes.f32 [180, 185]
187 Ops.INDEX dtypes.f32 [178, 55]
188 Ops.LOAD dtypes.f32 [187]
189 Ops.SUB dtypes.f32 [188, 185]
190 Ops.INDEX dtypes.f32 [178, 61]
191 Ops.LOAD dtypes.f32 [190]
192 Ops.SUB dtypes.f32 [191, 185]
193 Ops.INDEX dtypes.f32 [178, 67]
194 Ops.LOAD dtypes.f32 [193]
195 Ops.SUB dtypes.f32 [194, 185]
196 Ops.INDEX dtypes.f32 [178, 73]
197 Ops.LOAD dtypes.f32 [196]
198 Ops.SUB dtypes.f32 [197, 185]
199 Ops.INDEX dtypes.f32 [178, 79]
200 Ops.LOAD dtypes.f32 [199]
201 Ops.SUB dtypes.f32 [200, 185]
202 Ops.INDEX dtypes.f32 [178, 85]
203 Ops.LOAD dtypes.f32 [202]
204 Ops.SUB dtypes.f32 [203, 185]
205 Ops.INDEX dtypes.f32 [178, 91]
206 Ops.LOAD dtypes.f32 [205]
207 Ops.SUB dtypes.f32 [206, 185]
208 Ops.INDEX dtypes.f32 [178, 97]
209 Ops.LOAD dtypes.f32 [208]
210 Ops.SUB dtypes.f32 [209, 185]
211 Ops.INDEX dtypes.f32 [178, 43]
212 Ops.LOAD dtypes.f32 [211]
213 Ops.SUB dtypes.f32 [212, 185]
214 Ops.MUL dtypes.f32 [213, 213]
215 Ops.MULACC dtypes.f32 [210, 210, 214]
216 Ops.MULACC dtypes.f32 [207, 207, 215]
217 Ops.MULACC dtypes.f32 [204, 204, 216]
218 Ops.MULACC dtypes.f32 [201, 201, 217]
219 Ops.MULACC dtypes.f32 [198, 198, 218]
220 Ops.MULACC dtypes.f32 [195, 195, 219]
221 Ops.MULACC dtypes.f32 [192, 192, 220]
222 Ops.MULACC dtypes.f32 [189, 189, 221]
223 Ops.MULACC dtypes.f32 [186, 186, 222]
224 Ops.ADD dtypes.f32 [174, 223]
225 Ops.STORE dtypes.void [173, 224]
226 Ops.END dtypes.void [225, 26]
227 Ops.AFTER dtypes.i32 [17, 226]
228 Ops.RANGE dtypes.i32 [227] (AxisType.WEAK, 102)
229 Ops.AFTER dtypes.i32 [15, 228]
230 Ops.RANGE dtypes.i32 [229] (AxisType.WEAK, 103)
231 Ops.AFTER dtypes.f32 [164, 167, 230, 228]
232 Ops.INDEX dtypes.f32 [231, 9]
233 Ops.LOAD dtypes.f32 [232]
234 Ops.BUFFER dtypes.f32 [95] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
235 Ops.INDEX dtypes.f32 [234, 125]
236 Ops.AFTER dtypes.f32 [168, 226]
237 Ops.INDEX dtypes.f32 [236, 9]
238 Ops.LOAD dtypes.f32 [237]
239 Ops.STORE dtypes.void [235, 238]
240 Ops.BARRIER dtypes.void [239]
241 Ops.AFTER dtypes.f32 [234, 240]
242 Ops.SHL dtypes.i32 [230, 33]
243 Ops.ADD dtypes.i32 [242, 228]
244 Ops.INDEX dtypes.f32 [241, 243]
245 Ops.LOAD dtypes.f32 [244]
246 Ops.ADD dtypes.f32 [233, 245]
247 Ops.STORE dtypes.void [232, 246]
248 Ops.END dtypes.void [247, 230]
249 Ops.END dtypes.void [248, 228]
250 Ops.AFTER dtypes.f32 [164, 249]
251 Ops.INDEX dtypes.f32 [250, 9]
252 Ops.LOAD dtypes.f32 [251]
253 Ops.MUL dtypes.f32 [252, 145]
254 Ops.ADD dtypes.f32 [253, 148]
255 Ops.SQRT dtypes.f32 [254]
256 Ops.RECIP dtypes.f32 [255]
257 Ops.STORE dtypes.void [163, 256]
258 Ops.SINK dtypes.void [257] KernelInfo(name="r_64_32_4_2_10", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(10, AxisType.UPCAST))), estimates=Estimates(ops=1597440, lds=4915456, mem=655872), optimized=True)
259 Ops.IF dtypes.void [154, 163]
260 Ops.ENDIF dtypes.void [259]
261 Ops.LINEAR dtypes.void [157, 158, 5, 168, 164, 95, 234, 175, 159, 176, 177, 24, 25, 181, 182, 0, 2, 3, 183, 184, 185, 16, 17, 20, 14, 15, 19, 30, 178, 169, 8, 9, 170, 11, 12, 53, 54, 44, 45, 96, 35, 36, 89, 90, 40, 41, 83, 84, 32, 33, 77, 78, 71, 72, 65, 66, 59, 60, 42, 34, 171, 26, 37, 38, 39, 43, 55, 187, 188, 46, 179, 180, 97, 208, 209, 91, 205, 206, 85, 202, 203, 79, 199, 200, 73, 196, 197, 67, 193, 194, 61, 190, 191, 211, 212, 172, 173, 174, 213, 214, 189, 186, 210, 207, 204, 201, 198, 195, 192, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 236, 237, 238, 227, 165, 125, 235, 239, 240, 241, 166, 167, 228, 229, 230, 231, 232, 233, 242, 243, 244, 245, 246, 247, 248, 249, 160, 161, 250, 251, 252, 162, 163, 144, 145, 147, 148, 253, 254, 255, 256, 152, 153, 154, 259, 257, 260, 258]
262 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_32_4_2_10(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[128];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 64 */\n  float val2 = (*(((device float*)(val1))+gidx0));\n  int lidx0 = lid.x; /* 32 */\n  int lidx1 = lid.y; /* 4 */\n  int alu0 = (lidx1<<5);\n  *(buf0+0) = 0.0f;\n  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 2; Lidx0_0_0++) {\n    int alu2 = (alu0+(Lidx0_0_0*1280)+lidx0+(gidx0*2560));\n    float val3 = (*(((device float*)(val0))+(alu2+1024)));\n    float val4 = (*(((device float*)(val0))+(alu2+1152)));\n    float val5 = (*(((device float*)(val0))+(alu2+128)));\n    float val6 = (*(((device float*)(val0))+(alu2+256)));\n    float val7 = (*(((device float*)(val0))+(alu2+384)));\n    float val8 = (*(((device float*)(val0))+(alu2+512)));\n    float val9 = (*(((device float*)(val0))+(alu2+640)));\n    float val10 = (*(((device float*)(val0))+(alu2+768)));\n    float val11 = (*(((device float*)(val0))+(alu2+896)));\n    float val12 = (*(((device float*)(val0))+alu2));\n    float alu3 = (val12-val2);\n    float alu4 = (val3-val2);\n    float alu5 = (val4-val2);\n    float alu6 = (val5-val2);\n    float alu7 = (val6-val2);\n    float alu8 = (val7-val2);\n    float alu9 = (val8-val2);\n    float alu10 = (val9-val2);\n    float alu11 = (val10-val2);\n    float alu12 = (val11-val2);\n    *(buf0+0) = ((*(buf0+0))+fma(alu5,alu5,fma(alu4,alu4,fma(alu12,alu12,fma(alu11,alu11,fma(alu10,alu10,fma(alu9,alu9,fma(alu8,alu8,fma(alu7,alu7,fma(alu6,alu6,(alu3*alu3)))))))))));\n  }\n  *(buf2+(alu0+lidx0)) = (*(buf0+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf1+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 32; Lidx102++) {\n    for (int Lidx103 = 0; Lidx103 < 4; Lidx103++) {\n      float val13 = (*(buf2+((Lidx103<<5)+Lidx102)));\n      *(buf1+0) = ((*(buf1+0))+val13);\n    }\n  }\n  unsigned long val14 = (*(((device unsigned long*)(args_24))+0));\n  if (((lidx0==0)&(lidx1==0))) {\n    *(((device float*)(val14))+gidx0) = (1/sqrt((((*(buf1+0))*0.0003906250058207661f)+9.999999747378752e-06f)));\n  }\n}"
263 Ops.PROGRAM dtypes.void [258, 261, 262] ProgramInfo(global_size=(64, 1, 1), local_size=(32, 4, 1), params=(%1, %31, %49), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
264 Ops.SINK dtypes.void [156, 263]

