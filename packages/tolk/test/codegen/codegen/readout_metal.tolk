# tolk D89 D480 golden=9b7e198960e7709d0e06218dd79623ac
0 Ops.CONST dtypes.weakint [] 768
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 4
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.SPECIAL dtypes.i32 [3] "lidx0"
9 Ops.ADD dtypes.i32 [7, 8]
10 Ops.CONST dtypes.weakint [] 3
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SPECIAL dtypes.i32 [11] "gidx1"
13 Ops.CONST dtypes.weakint [] 8
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SHL dtypes.i32 [12, 14]
16 Ops.ADD dtypes.i32 [9, 15]
17 Ops.INDEX dtypes.f32 [1, 16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
20 Ops.AFTER dtypes.f32 [19, 12, 4, 8]
21 Ops.CONST dtypes.weakint [] 0
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.f32 [20, 22]
24 Ops.CONST dtypes.weakfloat [] 0.0
25 Ops.CAST dtypes.f32 [24] dtypes.f32
26 Ops.STORE dtypes.void [23, 25]
27 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
28 Ops.SPECIAL dtypes.i32 [3] "lidx1"
29 Ops.AFTER dtypes.f32 [27, 28, 12, 4, 8]
30 Ops.INDEX dtypes.f32 [29, 22]
31 Ops.STORE dtypes.void [30, 25]
32 Ops.RANGE dtypes.i32 [3] (AxisType.WEAK, 0)
33 Ops.AFTER dtypes.f32 [27, 31, 32]
34 Ops.INDEX dtypes.f32 [33, 22]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
37 Ops.AFTER dtypes.f32 [36, 28, 32, 12, 4, 8]
38 Ops.INDEX dtypes.f32 [37, 22]
39 Ops.STORE dtypes.void [38, 25]
40 Ops.CONST dtypes.weakint [] 64
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.AFTER dtypes.i32 [6, 32]
43 Ops.RANGE dtypes.i32 [42] (AxisType.WEAK, 0, 256)
44 Ops.AFTER dtypes.i32 [41, 43]
45 Ops.RANGE dtypes.i32 [44] (AxisType.WEAK, 1)
46 Ops.AFTER dtypes.f32 [36, 39, 45, 43]
47 Ops.INDEX dtypes.f32 [46, 22]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.CONST dtypes.weakint [] 196608
50 Ops.PARAM dtypes.f32 [49] ParamArg(slot=1, dtype=dtypes.f32)
51 Ops.CONST dtypes.weakint [] 192
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.MUL dtypes.i32 [32, 52]
54 Ops.CONST dtypes.weakint [] 48
55 Ops.CAST dtypes.i32 [54] dtypes.i32
56 Ops.MUL dtypes.i32 [43, 55]
57 Ops.ADD dtypes.i32 [53, 56]
58 Ops.MUL dtypes.i32 [28, 11]
59 Ops.ADD dtypes.i32 [57, 58]
60 Ops.ADD dtypes.i32 [59, 12]
61 Ops.CONST dtypes.weakint [] 3072
62 Ops.CAST dtypes.i32 [61] dtypes.i32
63 Ops.MUL dtypes.i32 [45, 62]
64 Ops.ADD dtypes.i32 [60, 63]
65 Ops.INDEX dtypes.f32 [50, 64]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.CONST dtypes.weakint [] 16777216
68 Ops.PARAM dtypes.f32 [67] ParamArg(slot=2, dtype=dtypes.f32)
69 Ops.SHL dtypes.i32 [45, 14]
70 Ops.ADD dtypes.i32 [9, 69]
71 Ops.CONST dtypes.weakint [] 20
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.SHL dtypes.i32 [32, 72]
74 Ops.CONST dtypes.weakint [] 18
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.SHL dtypes.i32 [43, 75]
77 Ops.ADD dtypes.i32 [73, 76]
78 Ops.CONST dtypes.weakint [] 14
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.SHL dtypes.i32 [28, 79]
81 Ops.ADD dtypes.i32 [77, 80]
82 Ops.ADD dtypes.i32 [70, 81]
83 Ops.INDEX dtypes.f32 [68, 82]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.ADD dtypes.f32 [66, 84]
86 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
87 Ops.CAST dtypes.f32 [86] dtypes.f32
88 Ops.MUL dtypes.f32 [85, 87]
89 Ops.EXP2 dtypes.f32 [88]
90 Ops.ADD dtypes.f32 [48, 89]
91 Ops.STORE dtypes.void [47, 90]
92 Ops.END dtypes.void [91, 45]
93 Ops.END dtypes.void [92, 43]
94 Ops.AFTER dtypes.f32 [36, 93]
95 Ops.INDEX dtypes.f32 [94, 22]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.ADD dtypes.f32 [35, 96]
98 Ops.STORE dtypes.void [34, 97]
99 Ops.END dtypes.void [98, 32]
100 Ops.AFTER dtypes.i32 [3, 99]
101 Ops.RANGE dtypes.i32 [100] (AxisType.WEAK, 105)
102 Ops.AFTER dtypes.f32 [19, 26, 101]
103 Ops.INDEX dtypes.f32 [102, 22]
104 Ops.LOAD dtypes.f32 [103]
105 Ops.CONST dtypes.weakint [] 256
106 Ops.BUFFER dtypes.f32 [105] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
107 Ops.SHL dtypes.i32 [8, 6]
108 Ops.ADD dtypes.i32 [107, 28]
109 Ops.INDEX dtypes.f32 [106, 108]
110 Ops.AFTER dtypes.f32 [27, 99]
111 Ops.INDEX dtypes.f32 [110, 22]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.STORE dtypes.void [109, 112]
114 Ops.BARRIER dtypes.void [113]
115 Ops.AFTER dtypes.f32 [106, 114]
116 Ops.ADD dtypes.i32 [107, 101]
117 Ops.INDEX dtypes.f32 [115, 116]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.ADD dtypes.f32 [104, 118]
120 Ops.STORE dtypes.void [103, 119]
121 Ops.END dtypes.void [120, 101]
122 Ops.AFTER dtypes.f32 [19, 121]
123 Ops.INDEX dtypes.f32 [122, 22]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.CMPEQ dtypes.bool [28, 22]
126 Ops.STORE dtypes.void [17, 124, 125]
127 Ops.SINK dtypes.void [126] KernelInfo(name="r_3_16_16_16_64_64", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL))), optimized=True)
128 Ops.CONST dtypes.weakint [] 24
129 Ops.PARAM dtypes.u8 [128] ParamArg(slot=0, dtype=dtypes.u8, name="args")
130 Ops.BITCAST dtypes.u64 [129] dtypes.u64
131 Ops.INDEX dtypes.u64 [130, 22]
132 Ops.LOAD dtypes.u64 [131]
133 Ops.REFPARAM dtypes.f32 [0, 132] ParamArg(slot=0, dtype=dtypes.f32)
134 Ops.INDEX dtypes.f32 [133, 16]
135 Ops.CAST dtypes.i32 [18] dtypes.i32
136 Ops.INDEX dtypes.u64 [130, 135]
137 Ops.LOAD dtypes.u64 [136]
138 Ops.REFPARAM dtypes.f32 [49, 137] ParamArg(slot=1, dtype=dtypes.f32)
139 Ops.INDEX dtypes.f32 [138, 64]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.CONST dtypes.weakint [] 2
142 Ops.CAST dtypes.i32 [141] dtypes.i32
143 Ops.INDEX dtypes.u64 [130, 142]
144 Ops.LOAD dtypes.u64 [143]
145 Ops.REFPARAM dtypes.f32 [67, 144] ParamArg(slot=2, dtype=dtypes.f32)
146 Ops.INDEX dtypes.f32 [145, 82]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.ADD dtypes.f32 [140, 147]
149 Ops.MUL dtypes.f32 [148, 87]
150 Ops.EXP2 dtypes.f32 [149]
151 Ops.ADD dtypes.f32 [48, 150]
152 Ops.STORE dtypes.void [47, 151]
153 Ops.END dtypes.void [152, 45]
154 Ops.END dtypes.void [153, 43]
155 Ops.AFTER dtypes.f32 [36, 154]
156 Ops.INDEX dtypes.f32 [155, 22]
157 Ops.LOAD dtypes.f32 [156]
158 Ops.ADD dtypes.f32 [35, 157]
159 Ops.STORE dtypes.void [34, 158]
160 Ops.END dtypes.void [159, 32]
161 Ops.AFTER dtypes.i32 [3, 160]
162 Ops.RANGE dtypes.i32 [161] (AxisType.WEAK, 105)
163 Ops.AFTER dtypes.f32 [19, 26, 162]
164 Ops.INDEX dtypes.f32 [163, 22]
165 Ops.LOAD dtypes.f32 [164]
166 Ops.AFTER dtypes.f32 [27, 160]
167 Ops.INDEX dtypes.f32 [166, 22]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.STORE dtypes.void [109, 168]
170 Ops.BARRIER dtypes.void [169]
171 Ops.AFTER dtypes.f32 [106, 170]
172 Ops.ADD dtypes.i32 [107, 162]
173 Ops.INDEX dtypes.f32 [171, 172]
174 Ops.LOAD dtypes.f32 [173]
175 Ops.ADD dtypes.f32 [165, 174]
176 Ops.STORE dtypes.void [164, 175]
177 Ops.END dtypes.void [176, 162]
178 Ops.AFTER dtypes.f32 [19, 177]
179 Ops.INDEX dtypes.f32 [178, 22]
180 Ops.LOAD dtypes.f32 [179]
181 Ops.STORE dtypes.void [134, 180]
182 Ops.SINK dtypes.void [181] KernelInfo(name="r_3_16_16_16_64_64", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL))), estimates=Estimates(ops=201732096, lds=403537920, mem=67898368), optimized=True)
183 Ops.IF dtypes.void [125, 134]
184 Ops.ENDIF dtypes.void [183]
185 Ops.LINEAR dtypes.void [128, 129, 18, 19, 27, 36, 105, 106, 130, 135, 136, 137, 141, 142, 143, 144, 21, 22, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 24, 25, 28, 29, 30, 40, 41, 49, 138, 51, 52, 54, 55, 58, 61, 62, 67, 145, 71, 72, 74, 75, 78, 79, 80, 86, 87, 31, 32, 37, 38, 42, 53, 73, 39, 43, 44, 56, 57, 59, 60, 76, 77, 81, 45, 46, 47, 48, 63, 64, 139, 140, 69, 70, 82, 146, 147, 148, 149, 150, 151, 152, 153, 154, 33, 34, 35, 155, 156, 157, 158, 159, 160, 166, 167, 168, 20, 23, 161, 107, 108, 109, 169, 170, 171, 26, 162, 163, 164, 165, 172, 173, 174, 175, 176, 177, 131, 132, 178, 179, 180, 0, 133, 15, 16, 134, 125, 183, 181, 184, 182]
186 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_3_16_16_16_64_64(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  threadgroup __attribute__((aligned(16))) float buf3[256];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 16 */\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int gidx1 = gid.y; /* 3 */\n  int lidx1 = lid.y; /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    *(buf2+0) = 0.0f;\n    for (int Lidx0_256 = 0; Lidx0_256 < 4; Lidx0_256++) {\n      for (int Lidx1 = 0; Lidx1 < 64; Lidx1++) {\n        float val2 = (*(((device float*)(val0))+((Lidx0*192)+(Lidx0_256*48)+(lidx1*3)+gidx1+(Lidx1*3072))));\n        float val3 = (*(((device float*)(val1))+(alu0+(Lidx1<<8)+((Lidx0<<20)+(Lidx0_256<<18)+(lidx1<<14)))));\n        *(buf2+0) = ((*(buf2+0))+exp2(((val2+val3)*1.4426950216293335f)));\n      }\n    }\n    *(buf1+0) = ((*(buf1+0))+(*(buf2+0)));\n  }\n  int alu8 = (lidx0<<4);\n  *(buf3+(alu8+lidx1)) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx105 = 0; Lidx105 < 16; Lidx105++) {\n    float val4 = (*(buf3+(alu8+Lidx105)));\n    *(buf0+0) = ((*(buf0+0))+val4);\n  }\n  unsigned long val5 = (*(((device unsigned long*)(args_24))+0));\n  if ((lidx1==0)) {\n    *(((device float*)(val5))+(alu0+(gidx1<<8))) = (*(buf0+0));\n  }\n}"
187 Ops.PROGRAM dtypes.void [182, 185, 186] ProgramInfo(global_size=(16, 3, 1), local_size=(16, 16, 1), params=(%1, %50, %68), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
188 Ops.SINK dtypes.void [127, 187]

