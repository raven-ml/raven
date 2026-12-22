# tolk D25 D89 D728 golden=1ad2df4651216c2e2f76bd87c57c5c1c
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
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
18 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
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
124 Ops.BUFFER dtypes.f32 [95] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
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
164 Ops.CAST dtypes.i32 [5] dtypes.i32
165 Ops.INDEX dtypes.u64 [159, 164]
166 Ops.LOAD dtypes.u64 [165]
167 Ops.REFPARAM dtypes.f32 [30, 166] ParamArg(slot=1, dtype=dtypes.f32)
168 Ops.INDEX dtypes.f32 [167, 46]
169 Ops.LOAD dtypes.f32 [168]
170 Ops.INDEX dtypes.u64 [159, 25]
171 Ops.LOAD dtypes.u64 [170]
172 Ops.REFPARAM dtypes.f32 [0, 171] ParamArg(slot=2, dtype=dtypes.f32)
173 Ops.INDEX dtypes.f32 [172, 3]
174 Ops.LOAD dtypes.f32 [173]
175 Ops.SUB dtypes.f32 [169, 174]
176 Ops.INDEX dtypes.f32 [167, 55]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.SUB dtypes.f32 [177, 174]
179 Ops.INDEX dtypes.f32 [167, 61]
180 Ops.LOAD dtypes.f32 [179]
181 Ops.SUB dtypes.f32 [180, 174]
182 Ops.INDEX dtypes.f32 [167, 67]
183 Ops.LOAD dtypes.f32 [182]
184 Ops.SUB dtypes.f32 [183, 174]
185 Ops.INDEX dtypes.f32 [167, 73]
186 Ops.LOAD dtypes.f32 [185]
187 Ops.SUB dtypes.f32 [186, 174]
188 Ops.INDEX dtypes.f32 [167, 79]
189 Ops.LOAD dtypes.f32 [188]
190 Ops.SUB dtypes.f32 [189, 174]
191 Ops.INDEX dtypes.f32 [167, 85]
192 Ops.LOAD dtypes.f32 [191]
193 Ops.SUB dtypes.f32 [192, 174]
194 Ops.INDEX dtypes.f32 [167, 91]
195 Ops.LOAD dtypes.f32 [194]
196 Ops.SUB dtypes.f32 [195, 174]
197 Ops.INDEX dtypes.f32 [167, 97]
198 Ops.LOAD dtypes.f32 [197]
199 Ops.SUB dtypes.f32 [198, 174]
200 Ops.INDEX dtypes.f32 [167, 43]
201 Ops.LOAD dtypes.f32 [200]
202 Ops.SUB dtypes.f32 [201, 174]
203 Ops.MUL dtypes.f32 [202, 202]
204 Ops.MULACC dtypes.f32 [199, 199, 203]
205 Ops.MULACC dtypes.f32 [196, 196, 204]
206 Ops.MULACC dtypes.f32 [193, 193, 205]
207 Ops.MULACC dtypes.f32 [190, 190, 206]
208 Ops.MULACC dtypes.f32 [187, 187, 207]
209 Ops.MULACC dtypes.f32 [184, 184, 208]
210 Ops.MULACC dtypes.f32 [181, 181, 209]
211 Ops.MULACC dtypes.f32 [178, 178, 210]
212 Ops.MULACC dtypes.f32 [175, 175, 211]
213 Ops.ADD dtypes.f32 [29, 212]
214 Ops.STORE dtypes.void [28, 213]
215 Ops.END dtypes.void [214, 26]
216 Ops.AFTER dtypes.i32 [17, 215]
217 Ops.RANGE dtypes.i32 [216] (AxisType.WEAK, 102)
218 Ops.AFTER dtypes.i32 [15, 217]
219 Ops.RANGE dtypes.i32 [218] (AxisType.WEAK, 103)
220 Ops.AFTER dtypes.f32 [6, 13, 219, 217]
221 Ops.INDEX dtypes.f32 [220, 9]
222 Ops.LOAD dtypes.f32 [221]
223 Ops.AFTER dtypes.f32 [18, 215]
224 Ops.INDEX dtypes.f32 [223, 9]
225 Ops.LOAD dtypes.f32 [224]
226 Ops.STORE dtypes.void [126, 225]
227 Ops.BARRIER dtypes.void [226]
228 Ops.AFTER dtypes.f32 [124, 227]
229 Ops.SHL dtypes.i32 [219, 33]
230 Ops.ADD dtypes.i32 [229, 217]
231 Ops.INDEX dtypes.f32 [228, 230]
232 Ops.LOAD dtypes.f32 [231]
233 Ops.ADD dtypes.f32 [222, 232]
234 Ops.STORE dtypes.void [221, 233]
235 Ops.END dtypes.void [234, 219]
236 Ops.END dtypes.void [235, 217]
237 Ops.AFTER dtypes.f32 [6, 236]
238 Ops.INDEX dtypes.f32 [237, 9]
239 Ops.LOAD dtypes.f32 [238]
240 Ops.MUL dtypes.f32 [239, 145]
241 Ops.ADD dtypes.f32 [240, 148]
242 Ops.SQRT dtypes.f32 [241]
243 Ops.RECIP dtypes.f32 [242]
244 Ops.STORE dtypes.void [163, 243]
245 Ops.SINK dtypes.void [244] KernelInfo(name="r_64_32_4_2_10", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(10, AxisType.UPCAST))), estimates=Estimates(ops=1597440, lds=4915456, mem=655872), optimized=True)
246 Ops.IF dtypes.void [154, 163]
247 Ops.ENDIF dtypes.void [246]
248 Ops.LINEAR dtypes.void [157, 158, 5, 6, 18, 95, 124, 159, 164, 165, 166, 24, 25, 170, 171, 0, 2, 3, 172, 173, 174, 8, 9, 11, 12, 14, 15, 16, 17, 19, 20, 21, 22, 30, 167, 32, 33, 34, 35, 36, 40, 41, 42, 44, 45, 53, 54, 59, 60, 65, 66, 71, 72, 77, 78, 83, 84, 89, 90, 96, 23, 26, 27, 28, 29, 37, 38, 39, 43, 46, 168, 169, 55, 176, 177, 61, 179, 180, 67, 182, 183, 73, 185, 186, 79, 188, 189, 85, 191, 192, 91, 194, 195, 97, 197, 198, 200, 201, 175, 178, 181, 184, 187, 190, 193, 196, 199, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 223, 224, 225, 7, 10, 216, 125, 126, 226, 227, 228, 13, 217, 218, 219, 220, 221, 222, 229, 230, 231, 232, 233, 234, 235, 236, 160, 161, 237, 238, 239, 162, 163, 144, 145, 240, 147, 148, 241, 242, 243, 152, 153, 154, 246, 244, 247, 245]
249 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_32_4_2_10(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[128];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 64 */\n  float val2 = (*(((device float*)(val1))+gidx0));\n  int lidx1 = lid.y; /* 4 */\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = (lidx1<<5);\n  *(buf1+0) = 0.0f;\n  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 2; Lidx0_0_0++) {\n    int alu2 = (alu0+(Lidx0_0_0*1280)+lidx0+(gidx0*2560));\n    float val3 = (*(((device float*)(val0))+(alu2+1152)));\n    float val4 = (*(((device float*)(val0))+(alu2+1024)));\n    float val5 = (*(((device float*)(val0))+(alu2+896)));\n    float val6 = (*(((device float*)(val0))+(alu2+768)));\n    float val7 = (*(((device float*)(val0))+(alu2+640)));\n    float val8 = (*(((device float*)(val0))+(alu2+512)));\n    float val9 = (*(((device float*)(val0))+(alu2+384)));\n    float val10 = (*(((device float*)(val0))+(alu2+256)));\n    float val11 = (*(((device float*)(val0))+(alu2+128)));\n    float val12 = (*(((device float*)(val0))+alu2));\n    float alu3 = (val3-val2);\n    float alu4 = (val4-val2);\n    float alu5 = (val5-val2);\n    float alu6 = (val6-val2);\n    float alu7 = (val7-val2);\n    float alu8 = (val8-val2);\n    float alu9 = (val9-val2);\n    float alu10 = (val10-val2);\n    float alu11 = (val11-val2);\n    float alu12 = (val12-val2);\n    *(buf1+0) = ((*(buf1+0))+fma(alu3,alu3,fma(alu4,alu4,fma(alu5,alu5,fma(alu6,alu6,fma(alu7,alu7,fma(alu8,alu8,fma(alu9,alu9,fma(alu10,alu10,fma(alu11,alu11,(alu12*alu12)))))))))));\n  }\n  *(buf2+(alu0+lidx0)) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 32; Lidx102++) {\n    for (int Lidx103 = 0; Lidx103 < 4; Lidx103++) {\n      float val13 = (*(buf2+((Lidx103<<5)+Lidx102)));\n      *(buf0+0) = ((*(buf0+0))+val13);\n    }\n  }\n  unsigned long val14 = (*(((device unsigned long*)(args_24))+0));\n  if (((lidx0==0)&(lidx1==0))) {\n    *(((device float*)(val14))+gidx0) = (1/sqrt((((*(buf0+0))*0.0003906250058207661f)+9.999999747378752e-06f)));\n  }\n}"
250 Ops.PROGRAM dtypes.void [245, 248, 249] ProgramInfo(global_size=(64, 1, 1), local_size=(32, 4, 1), params=(%1, %31, %49), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
251 Ops.SINK dtypes.void [156, 250]

