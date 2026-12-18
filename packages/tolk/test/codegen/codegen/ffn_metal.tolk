# tolk D89 golden=e647c79440ce06dced50050d618a0f75
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 128
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [4] "lidx0"
10 Ops.ADD dtypes.i32 [8, 9]
11 Ops.INDEX dtypes.f32 [2, 10]
12 Ops.CONST dtypes.weakint [] 2
13 Ops.BUFFER dtypes.f32 [12] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
14 Ops.AFTER dtypes.f32 [13, 5, 9]
15 Ops.CONST dtypes.weakint [] 0
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.f32 [14, 16]
18 Ops.CONST dtypes.weakfloat [] 0.0
19 Ops.CAST dtypes.f32 [18] dtypes.f32
20 Ops.STORE dtypes.void [17, 19]
21 Ops.CONST dtypes.weakint [] 1
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.f32 [14, 22]
24 Ops.STORE dtypes.void [23, 19]
25 Ops.CONST dtypes.weakint [] 64
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.RANGE dtypes.i32 [26] (AxisType.WEAK, 105)
28 Ops.AFTER dtypes.f32 [13, 20, 24, 27]
29 Ops.INDEX dtypes.f32 [28, 16]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.CONST dtypes.weakint [] 1024
32 Ops.BUFFER dtypes.f32 [31] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
33 Ops.CONST dtypes.weakint [] 7
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.SHL dtypes.i32 [9, 34]
36 Ops.SPECIAL dtypes.i32 [26] "lidx1"
37 Ops.SHL dtypes.i32 [36, 22]
38 Ops.ADD dtypes.i32 [35, 37]
39 Ops.CAST dtypes.i32 [12] dtypes.i32
40 Ops.SHRINK dtypes.f32 [32, 38, 39]
41 Ops.PARAM dtypes.f32 [25] ParamArg(slot=1, dtype=dtypes.f32)
42 Ops.INDEX dtypes.f32 [41, 36]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.CONST dtypes.weakint [] 8192
45 Ops.PARAM dtypes.f32 [44] ParamArg(slot=2, dtype=dtypes.f32)
46 Ops.SHL dtypes.i32 [36, 34]
47 Ops.ADD dtypes.i32 [10, 46]
48 Ops.INDEX dtypes.f32 [45, 47]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.MUL dtypes.f32 [43, 49]
51 Ops.ADD dtypes.i32 [47, 4]
52 Ops.INDEX dtypes.f32 [45, 51]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.MUL dtypes.f32 [43, 53]
55 Ops.STACK dtypes.f32 [50, 54]
56 Ops.STORE dtypes.void [40, 55]
57 Ops.AFTER dtypes.void [0, 56]
58 Ops.BARRIER dtypes.void [57]
59 Ops.AFTER dtypes.f32 [32, 58]
60 Ops.SHL dtypes.i32 [27, 22]
61 Ops.ADD dtypes.i32 [35, 60]
62 Ops.SHRINK dtypes.f32 [59, 61, 39]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.INDEX dtypes.f32 [63, 16]
65 Ops.ADD dtypes.f32 [30, 64]
66 Ops.STORE dtypes.void [29, 65]
67 Ops.INDEX dtypes.f32 [28, 22]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.INDEX dtypes.f32 [63, 22]
70 Ops.ADD dtypes.f32 [68, 69]
71 Ops.STORE dtypes.void [67, 70]
72 Ops.BUFFER dtypes.f32 [12] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
73 Ops.AFTER dtypes.f32 [72, 5, 9]
74 Ops.INDEX dtypes.f32 [73, 16]
75 Ops.STORE dtypes.void [74, 19]
76 Ops.INDEX dtypes.f32 [73, 22]
77 Ops.STORE dtypes.void [76, 19]
78 Ops.AFTER dtypes.f32 [72, 75, 77, 27]
79 Ops.INDEX dtypes.f32 [78, 16]
80 Ops.LOAD dtypes.f32 [79]
81 Ops.BUFFER dtypes.f32 [31] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
82 Ops.SHRINK dtypes.f32 [81, 38, 39]
83 Ops.PARAM dtypes.f32 [44] ParamArg(slot=3, dtype=dtypes.f32)
84 Ops.INDEX dtypes.f32 [83, 47]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.MUL dtypes.f32 [43, 85]
87 Ops.INDEX dtypes.f32 [83, 51]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.MUL dtypes.f32 [43, 88]
90 Ops.STACK dtypes.f32 [86, 89]
91 Ops.STORE dtypes.void [82, 90]
92 Ops.AFTER dtypes.void [0, 91]
93 Ops.BARRIER dtypes.void [92]
94 Ops.AFTER dtypes.f32 [81, 93]
95 Ops.SHRINK dtypes.f32 [94, 61, 39]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.INDEX dtypes.f32 [96, 16]
98 Ops.ADD dtypes.f32 [80, 97]
99 Ops.STORE dtypes.void [79, 98]
100 Ops.INDEX dtypes.f32 [78, 22]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.INDEX dtypes.f32 [96, 22]
103 Ops.ADD dtypes.f32 [101, 102]
104 Ops.STORE dtypes.void [100, 103]
105 Ops.AFTER dtypes.void [0, 66, 71, 99, 104]
106 Ops.END dtypes.void [105, 27]
107 Ops.AFTER dtypes.f32 [13, 106]
108 Ops.INDEX dtypes.f32 [107, 16]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.CONST dtypes.weakfloat [] 1.0
111 Ops.CAST dtypes.f32 [110] dtypes.f32
112 Ops.CONST dtypes.weakfloat [] -1.4426950216293335
113 Ops.CAST dtypes.f32 [112] dtypes.f32
114 Ops.MUL dtypes.f32 [109, 113]
115 Ops.EXP2 dtypes.f32 [114]
116 Ops.ADD dtypes.f32 [111, 115]
117 Ops.RECIP dtypes.f32 [116]
118 Ops.MUL dtypes.f32 [109, 117]
119 Ops.AFTER dtypes.f32 [72, 106]
120 Ops.INDEX dtypes.f32 [119, 16]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.MUL dtypes.f32 [118, 121]
123 Ops.CMPEQ dtypes.bool [36, 16]
124 Ops.STORE dtypes.void [11, 122, 123]
125 Ops.ADD dtypes.i32 [10, 4]
126 Ops.INDEX dtypes.f32 [2, 125]
127 Ops.INDEX dtypes.f32 [107, 22]
128 Ops.LOAD dtypes.f32 [127]
129 Ops.MUL dtypes.f32 [128, 113]
130 Ops.EXP2 dtypes.f32 [129]
131 Ops.ADD dtypes.f32 [111, 130]
132 Ops.RECIP dtypes.f32 [131]
133 Ops.MUL dtypes.f32 [128, 132]
134 Ops.INDEX dtypes.f32 [119, 22]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.MUL dtypes.f32 [133, 135]
137 Ops.STORE dtypes.void [126, 136, 123]
138 Ops.AFTER dtypes.void [0, 124, 137]
139 Ops.SINK dtypes.void [138] KernelInfo(name="r_8_8_64_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), optimized=True)
140 Ops.CONST dtypes.weakint [] 32
141 Ops.PARAM dtypes.u8 [140] ParamArg(slot=0, dtype=dtypes.u8, name="args")
142 Ops.BITCAST dtypes.u64 [141] dtypes.u64
143 Ops.INDEX dtypes.u64 [142, 16]
144 Ops.LOAD dtypes.u64 [143]
145 Ops.REFPARAM dtypes.f32 [1, 144] ParamArg(slot=0, dtype=dtypes.f32)
146 Ops.INDEX dtypes.f32 [145, 10]
147 Ops.INDEX dtypes.u64 [142, 22]
148 Ops.LOAD dtypes.u64 [147]
149 Ops.REFPARAM dtypes.f32 [25, 148] ParamArg(slot=1, dtype=dtypes.f32)
150 Ops.INDEX dtypes.f32 [149, 36]
151 Ops.LOAD dtypes.f32 [150]
152 Ops.INDEX dtypes.u64 [142, 39]
153 Ops.LOAD dtypes.u64 [152]
154 Ops.REFPARAM dtypes.f32 [44, 153] ParamArg(slot=2, dtype=dtypes.f32)
155 Ops.INDEX dtypes.f32 [154, 47]
156 Ops.LOAD dtypes.f32 [155]
157 Ops.MUL dtypes.f32 [151, 156]
158 Ops.INDEX dtypes.f32 [154, 51]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.MUL dtypes.f32 [151, 159]
161 Ops.STACK dtypes.f32 [157, 160]
162 Ops.STORE dtypes.void [40, 161]
163 Ops.AFTER dtypes.void [0, 162]
164 Ops.BARRIER dtypes.void [163]
165 Ops.AFTER dtypes.f32 [32, 164]
166 Ops.SHRINK dtypes.f32 [165, 61, 39]
167 Ops.LOAD dtypes.f32 [166]
168 Ops.INDEX dtypes.f32 [167, 16]
169 Ops.ADD dtypes.f32 [30, 168]
170 Ops.STORE dtypes.void [29, 169]
171 Ops.INDEX dtypes.f32 [167, 22]
172 Ops.ADD dtypes.f32 [68, 171]
173 Ops.STORE dtypes.void [67, 172]
174 Ops.CONST dtypes.weakint [] 3
175 Ops.CAST dtypes.i32 [174] dtypes.i32
176 Ops.INDEX dtypes.u64 [142, 175]
177 Ops.LOAD dtypes.u64 [176]
178 Ops.REFPARAM dtypes.f32 [44, 177] ParamArg(slot=3, dtype=dtypes.f32)
179 Ops.INDEX dtypes.f32 [178, 47]
180 Ops.LOAD dtypes.f32 [179]
181 Ops.MUL dtypes.f32 [151, 180]
182 Ops.INDEX dtypes.f32 [178, 51]
183 Ops.LOAD dtypes.f32 [182]
184 Ops.MUL dtypes.f32 [151, 183]
185 Ops.STACK dtypes.f32 [181, 184]
186 Ops.STORE dtypes.void [82, 185]
187 Ops.AFTER dtypes.void [0, 186]
188 Ops.BARRIER dtypes.void [187]
189 Ops.AFTER dtypes.f32 [81, 188]
190 Ops.SHRINK dtypes.f32 [189, 61, 39]
191 Ops.LOAD dtypes.f32 [190]
192 Ops.INDEX dtypes.f32 [191, 16]
193 Ops.ADD dtypes.f32 [80, 192]
194 Ops.STORE dtypes.void [79, 193]
195 Ops.INDEX dtypes.f32 [191, 22]
196 Ops.ADD dtypes.f32 [101, 195]
197 Ops.STORE dtypes.void [100, 196]
198 Ops.AFTER dtypes.void [0, 170, 173, 194, 197]
199 Ops.END dtypes.void [198, 27]
200 Ops.AFTER dtypes.f32 [13, 199]
201 Ops.INDEX dtypes.f32 [200, 16]
202 Ops.LOAD dtypes.f32 [201]
203 Ops.MUL dtypes.f32 [202, 113]
204 Ops.EXP2 dtypes.f32 [203]
205 Ops.ADD dtypes.f32 [111, 204]
206 Ops.RECIP dtypes.f32 [205]
207 Ops.MUL dtypes.f32 [202, 206]
208 Ops.AFTER dtypes.f32 [72, 199]
209 Ops.INDEX dtypes.f32 [208, 16]
210 Ops.LOAD dtypes.f32 [209]
211 Ops.MUL dtypes.f32 [207, 210]
212 Ops.STORE dtypes.void [146, 211]
213 Ops.INDEX dtypes.f32 [145, 125]
214 Ops.INDEX dtypes.f32 [200, 22]
215 Ops.LOAD dtypes.f32 [214]
216 Ops.MUL dtypes.f32 [215, 113]
217 Ops.EXP2 dtypes.f32 [216]
218 Ops.ADD dtypes.f32 [111, 217]
219 Ops.RECIP dtypes.f32 [218]
220 Ops.MUL dtypes.f32 [215, 219]
221 Ops.INDEX dtypes.f32 [208, 22]
222 Ops.LOAD dtypes.f32 [221]
223 Ops.MUL dtypes.f32 [220, 222]
224 Ops.STORE dtypes.void [213, 223]
225 Ops.AFTER dtypes.void [0, 212, 224]
226 Ops.SINK dtypes.void [225] KernelInfo(name="r_8_8_64_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), estimates=Estimates(ops=1118208, lds=4358400, mem=66304), optimized=True)
227 Ops.IF dtypes.void [123, 146]
228 Ops.ENDIF dtypes.void [227]
229 Ops.IF dtypes.void [123, 213]
230 Ops.ENDIF dtypes.void [229]
231 Ops.LINEAR dtypes.void [140, 141, 12, 13, 72, 31, 32, 81, 142, 21, 22, 147, 148, 25, 26, 36, 149, 150, 151, 39, 152, 153, 3, 4, 5, 6, 7, 8, 9, 10, 33, 34, 44, 154, 46, 47, 155, 156, 51, 158, 159, 174, 175, 176, 177, 178, 179, 180, 182, 183, 0, 15, 16, 14, 17, 18, 19, 23, 35, 37, 38, 40, 157, 160, 161, 162, 163, 164, 165, 73, 74, 76, 82, 181, 184, 185, 186, 187, 188, 189, 20, 24, 75, 77, 27, 28, 29, 30, 60, 61, 166, 167, 67, 68, 78, 79, 80, 190, 191, 100, 101, 168, 169, 171, 172, 192, 193, 195, 196, 170, 173, 194, 197, 198, 199, 143, 144, 200, 201, 202, 208, 209, 210, 214, 215, 221, 222, 1, 145, 146, 110, 111, 112, 113, 203, 204, 205, 206, 207, 211, 123, 125, 213, 216, 217, 218, 219, 220, 223, 227, 212, 228, 229, 224, 230, 225, 226]
232 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_8_8_64_2(device unsigned char* args_32, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  float buf1[2];\n  threadgroup __attribute__((aligned(16))) float buf2[1024];\n  threadgroup __attribute__((aligned(16))) float buf3[1024];\n  unsigned long val0 = (*(((device unsigned long*)(args_32))+1));\n  int lidx1 = lid.y; /* 64 */\n  float val1 = (*(((device float*)(val0))+lidx1));\n  unsigned long val2 = (*(((device unsigned long*)(args_32))+2));\n  int gidx0 = gid.x; /* 8 */\n  int lidx0 = lid.x; /* 8 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<7));\n  float val3 = (*(((device float*)(val2))+alu1));\n  int alu2 = (alu1+8);\n  float val4 = (*(((device float*)(val2))+alu2));\n  unsigned long val5 = (*(((device unsigned long*)(args_32))+3));\n  float val6 = (*(((device float*)(val5))+alu1));\n  float val7 = (*(((device float*)(val5))+alu2));\n  int alu3 = (lidx0<<7);\n  int alu4 = (alu3+(lidx1<<1));\n  *((threadgroup __attribute__((aligned(16))) float2*)((buf2+alu4))) = float2((val1*val3),(val1*val4));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *((threadgroup __attribute__((aligned(16))) float2*)((buf3+alu4))) = float2((val1*val6),(val1*val7));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf1+0) = 0.0f;\n  *(buf1+1) = 0.0f;\n  for (int Lidx105 = 0; Lidx105 < 64; Lidx105++) {\n    int alu13 = (alu3+(Lidx105<<1));\n    float2 val8 = (*((threadgroup __attribute__((aligned(16))) float2*)((buf2+alu13))));\n    float2 val9 = (*((threadgroup __attribute__((aligned(16))) float2*)((buf3+alu13))));\n    *(buf0+0) = ((*(buf0+0))+val8.x);\n    *(buf0+1) = ((*(buf0+1))+val8.y);\n    *(buf1+0) = ((*(buf1+0))+val9.x);\n    *(buf1+1) = ((*(buf1+1))+val9.y);\n  }\n  unsigned long val10 = (*(((device unsigned long*)(args_32))+0));\n  float val11 = (*(buf0+0));\n  float val12 = (*(buf0+1));\n  bool alu19 = (lidx1==0);\n  if (alu19) {\n    *(((device float*)(val10))+alu0) = (val11*(1/(1.0f+exp2((val11*-1.4426950216293335f))))*(*(buf1+0)));\n  }\n  if (alu19) {\n    *(((device float*)(val10))+(alu0+8)) = (val12*(1/(1.0f+exp2((val12*-1.4426950216293335f))))*(*(buf1+1)));\n  }\n}"
233 Ops.PROGRAM dtypes.void [226, 231, 232] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 64, 1), params=(%2, %41, %45, %83), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
234 Ops.SINK dtypes.void [139, 233]

