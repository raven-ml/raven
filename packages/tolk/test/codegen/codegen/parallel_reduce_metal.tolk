# tolk D25 D89 D563 D735 golden=d64c5be43d770a45ace3904947a7553b
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 1
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 16
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.AFTER dtypes.f32 [2, 5]
7 Ops.CONST dtypes.weakint [] 0
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.INDEX dtypes.f32 [6, 8]
10 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CMPEQ dtypes.bool [5, 8]
12 Ops.CAST dtypes.i32 [1] dtypes.i32
13 Ops.WHERE dtypes.i32 [11, 12, 8]
14 Ops.BUFFER dtypes.f32 [3] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
15 Ops.INDEX dtypes.f32 [14, 5]
16 Ops.CONST dtypes.weakint [] 128
17 Ops.PARAM dtypes.f32 [16] ParamArg(slot=0, dtype=dtypes.f32)
18 Ops.INDEX dtypes.f32 [17, 5]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.ADD dtypes.i32 [5, 4]
21 Ops.INDEX dtypes.f32 [17, 20]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.ADD dtypes.f32 [19, 22]
24 Ops.CONST dtypes.weakint [] 32
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.ADD dtypes.i32 [5, 25]
27 Ops.INDEX dtypes.f32 [17, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [23, 28]
30 Ops.CONST dtypes.weakint [] 48
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [5, 31]
33 Ops.INDEX dtypes.f32 [17, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.ADD dtypes.f32 [29, 34]
36 Ops.CONST dtypes.weakint [] 64
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [5, 37]
39 Ops.INDEX dtypes.f32 [17, 38]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.ADD dtypes.f32 [35, 40]
42 Ops.CONST dtypes.weakint [] 80
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.ADD dtypes.i32 [5, 43]
45 Ops.INDEX dtypes.f32 [17, 44]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.ADD dtypes.f32 [41, 46]
48 Ops.CONST dtypes.weakint [] 96
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.ADD dtypes.i32 [5, 49]
51 Ops.INDEX dtypes.f32 [17, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.ADD dtypes.f32 [47, 52]
54 Ops.CONST dtypes.weakint [] 112
55 Ops.CAST dtypes.i32 [54] dtypes.i32
56 Ops.ADD dtypes.i32 [5, 55]
57 Ops.INDEX dtypes.f32 [17, 56]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.ADD dtypes.f32 [53, 58]
60 Ops.STORE dtypes.void [15, 59]
61 Ops.BARRIER dtypes.void [60]
62 Ops.BUFFER dtypes.f32 [3] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
63 Ops.INDEX dtypes.f32 [62, 5]
64 Ops.MUL dtypes.f32 [19, 19]
65 Ops.MULACC dtypes.f32 [22, 22, 64]
66 Ops.MULACC dtypes.f32 [28, 28, 65]
67 Ops.MULACC dtypes.f32 [34, 34, 66]
68 Ops.MULACC dtypes.f32 [40, 40, 67]
69 Ops.MULACC dtypes.f32 [46, 46, 68]
70 Ops.MULACC dtypes.f32 [52, 52, 69]
71 Ops.MULACC dtypes.f32 [58, 58, 70]
72 Ops.STORE dtypes.void [63, 71]
73 Ops.BARRIER dtypes.void [72]
74 Ops.AFTER dtypes.i32 [13, 5, 61, 73]
75 Ops.RANGE dtypes.i32 [74] (AxisType.LOOP, 102)
76 Ops.AFTER dtypes.f32 [10, 75]
77 Ops.INDEX dtypes.f32 [76, 8]
78 Ops.CONST dtypes.weakfloat [] 0.0
79 Ops.CAST dtypes.f32 [78] dtypes.f32
80 Ops.STORE dtypes.void [77, 79]
81 Ops.AFTER dtypes.i32 [4, 75]
82 Ops.AFTER dtypes.i32 [81, 75]
83 Ops.RANGE dtypes.i32 [82] (AxisType.WEAK, 101)
84 Ops.AFTER dtypes.f32 [10, 80, 83]
85 Ops.INDEX dtypes.f32 [84, 8]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.AFTER dtypes.f32 [14, 61]
88 Ops.INDEX dtypes.f32 [87, 83]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.ADD dtypes.f32 [86, 89]
91 Ops.STORE dtypes.void [85, 90]
92 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
93 Ops.AFTER dtypes.f32 [92, 75]
94 Ops.INDEX dtypes.f32 [93, 8]
95 Ops.STORE dtypes.void [94, 79]
96 Ops.AFTER dtypes.f32 [92, 95, 83]
97 Ops.INDEX dtypes.f32 [96, 8]
98 Ops.LOAD dtypes.f32 [97]
99 Ops.AFTER dtypes.f32 [62, 73]
100 Ops.INDEX dtypes.f32 [99, 83]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.ADD dtypes.f32 [98, 101]
103 Ops.STORE dtypes.void [97, 102]
104 Ops.AFTER dtypes.void [0, 91, 103]
105 Ops.END dtypes.void [104, 83]
106 Ops.AFTER dtypes.f32 [10, 105]
107 Ops.INDEX dtypes.f32 [106, 8]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.STORE dtypes.void [9, 108]
110 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
111 Ops.AFTER dtypes.f32 [110, 5]
112 Ops.INDEX dtypes.f32 [111, 8]
113 Ops.AFTER dtypes.f32 [92, 105]
114 Ops.INDEX dtypes.f32 [113, 8]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.STORE dtypes.void [112, 115]
117 Ops.AFTER dtypes.void [0, 109, 116]
118 Ops.END dtypes.void [117, 75]
119 Ops.SINK dtypes.void [118, 118] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
120 Ops.CONST dtypes.weakint [] 24
121 Ops.PARAM dtypes.u8 [120] ParamArg(slot=0, dtype=dtypes.u8, name="args")
122 Ops.BITCAST dtypes.u64 [121] dtypes.u64
123 Ops.INDEX dtypes.u64 [122, 12]
124 Ops.LOAD dtypes.u64 [123]
125 Ops.REFPARAM dtypes.f32 [1, 124] ParamArg(slot=1, dtype=dtypes.f32)
126 Ops.AFTER dtypes.f32 [125, 5]
127 Ops.INDEX dtypes.f32 [126, 8]
128 Ops.INDEX dtypes.u64 [122, 8]
129 Ops.LOAD dtypes.u64 [128]
130 Ops.REFPARAM dtypes.f32 [16, 129] ParamArg(slot=0, dtype=dtypes.f32)
131 Ops.INDEX dtypes.f32 [130, 5]
132 Ops.LOAD dtypes.f32 [131]
133 Ops.INDEX dtypes.f32 [130, 20]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.ADD dtypes.f32 [132, 134]
136 Ops.INDEX dtypes.f32 [130, 26]
137 Ops.LOAD dtypes.f32 [136]
138 Ops.ADD dtypes.f32 [135, 137]
139 Ops.INDEX dtypes.f32 [130, 32]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.ADD dtypes.f32 [138, 140]
142 Ops.INDEX dtypes.f32 [130, 38]
143 Ops.LOAD dtypes.f32 [142]
144 Ops.ADD dtypes.f32 [141, 143]
145 Ops.INDEX dtypes.f32 [130, 44]
146 Ops.LOAD dtypes.f32 [145]
147 Ops.ADD dtypes.f32 [144, 146]
148 Ops.INDEX dtypes.f32 [130, 50]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.ADD dtypes.f32 [147, 149]
151 Ops.INDEX dtypes.f32 [130, 56]
152 Ops.LOAD dtypes.f32 [151]
153 Ops.ADD dtypes.f32 [150, 152]
154 Ops.STORE dtypes.void [15, 153]
155 Ops.BARRIER dtypes.void [154]
156 Ops.MUL dtypes.f32 [132, 132]
157 Ops.MULACC dtypes.f32 [134, 134, 156]
158 Ops.MULACC dtypes.f32 [137, 137, 157]
159 Ops.MULACC dtypes.f32 [140, 140, 158]
160 Ops.MULACC dtypes.f32 [143, 143, 159]
161 Ops.MULACC dtypes.f32 [146, 146, 160]
162 Ops.MULACC dtypes.f32 [149, 149, 161]
163 Ops.MULACC dtypes.f32 [152, 152, 162]
164 Ops.STORE dtypes.void [63, 163]
165 Ops.BARRIER dtypes.void [164]
166 Ops.AFTER dtypes.i32 [13, 5, 155, 165]
167 Ops.RANGE dtypes.i32 [166] (AxisType.LOOP, 102)
168 Ops.AFTER dtypes.f32 [10, 167]
169 Ops.INDEX dtypes.f32 [168, 8]
170 Ops.STORE dtypes.void [169, 79]
171 Ops.AFTER dtypes.i32 [4, 167]
172 Ops.AFTER dtypes.i32 [171, 167]
173 Ops.RANGE dtypes.i32 [172] (AxisType.WEAK, 101)
174 Ops.AFTER dtypes.f32 [10, 170, 173]
175 Ops.INDEX dtypes.f32 [174, 8]
176 Ops.LOAD dtypes.f32 [175]
177 Ops.AFTER dtypes.f32 [14, 155]
178 Ops.INDEX dtypes.f32 [177, 173]
179 Ops.LOAD dtypes.f32 [178]
180 Ops.ADD dtypes.f32 [176, 179]
181 Ops.STORE dtypes.void [175, 180]
182 Ops.AFTER dtypes.f32 [92, 167]
183 Ops.INDEX dtypes.f32 [182, 8]
184 Ops.STORE dtypes.void [183, 79]
185 Ops.AFTER dtypes.f32 [92, 184, 173]
186 Ops.INDEX dtypes.f32 [185, 8]
187 Ops.LOAD dtypes.f32 [186]
188 Ops.AFTER dtypes.f32 [62, 165]
189 Ops.INDEX dtypes.f32 [188, 173]
190 Ops.LOAD dtypes.f32 [189]
191 Ops.ADD dtypes.f32 [187, 190]
192 Ops.STORE dtypes.void [186, 191]
193 Ops.AFTER dtypes.void [0, 181, 192]
194 Ops.END dtypes.void [193, 173]
195 Ops.AFTER dtypes.f32 [10, 194]
196 Ops.INDEX dtypes.f32 [195, 8]
197 Ops.LOAD dtypes.f32 [196]
198 Ops.STORE dtypes.void [127, 197]
199 Ops.CONST dtypes.weakint [] 2
200 Ops.CAST dtypes.i32 [199] dtypes.i32
201 Ops.INDEX dtypes.u64 [122, 200]
202 Ops.LOAD dtypes.u64 [201]
203 Ops.REFPARAM dtypes.f32 [1, 202] ParamArg(slot=2, dtype=dtypes.f32)
204 Ops.AFTER dtypes.f32 [203, 5]
205 Ops.INDEX dtypes.f32 [204, 8]
206 Ops.AFTER dtypes.f32 [92, 194]
207 Ops.INDEX dtypes.f32 [206, 8]
208 Ops.LOAD dtypes.f32 [207]
209 Ops.STORE dtypes.void [205, 208]
210 Ops.AFTER dtypes.void [0, 198, 209]
211 Ops.END dtypes.void [210, 167]
212 Ops.SINK dtypes.void [211, 211] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=896, lds=2816, mem=520), optimized=True)
213 Ops.LINEAR dtypes.void [120, 121, 1, 10, 92, 3, 14, 62, 122, 12, 123, 124, 7, 8, 128, 129, 4, 5, 16, 130, 131, 132, 20, 133, 134, 24, 25, 26, 136, 137, 30, 31, 32, 139, 140, 36, 37, 38, 142, 143, 42, 43, 44, 145, 146, 48, 49, 50, 148, 149, 54, 55, 56, 151, 152, 199, 200, 201, 202, 0, 125, 126, 127, 11, 13, 15, 135, 138, 141, 144, 147, 150, 153, 154, 155, 63, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 78, 79, 177, 188, 203, 204, 205, 167, 168, 169, 171, 172, 182, 183, 170, 184, 173, 174, 175, 176, 178, 179, 185, 186, 187, 189, 190, 180, 191, 181, 192, 193, 194, 195, 196, 197, 206, 207, 208, 198, 209, 210, 211, 212]
214 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void parallel_reduce(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[16];\n  threadgroup __attribute__((aligned(16))) float buf3[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+0));\n  int lidx0 = lid.x; /* 16 */\n  float val2 = (*(((device float*)(val1))+lidx0));\n  float val3 = (*(((device float*)(val1))+(lidx0+16)));\n  float val4 = (*(((device float*)(val1))+(lidx0+32)));\n  float val5 = (*(((device float*)(val1))+(lidx0+48)));\n  float val6 = (*(((device float*)(val1))+(lidx0+64)));\n  float val7 = (*(((device float*)(val1))+(lidx0+80)));\n  float val8 = (*(((device float*)(val1))+(lidx0+96)));\n  float val9 = (*(((device float*)(val1))+(lidx0+112)));\n  unsigned long val10 = (*(((device unsigned long*)(args_24))+2));\n  int alu0 = ((lidx0==0)?1:0);\n  *(buf2+lidx0) = (val2+val3+val4+val5+val6+val7+val8+val9);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf3+lidx0) = fma(val9,val9,fma(val8,val8,fma(val7,val7,fma(val6,val6,fma(val5,val5,fma(val4,val4,fma(val3,val3,(val2*val2))))))));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx102 = 0; Lidx102 < alu0; Lidx102++) {\n    *(buf0+0) = 0.0f;\n    *(buf1+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val11 = (*(buf2+Lidx101));\n      float val12 = (*(buf3+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val11);\n      *(buf1+0) = ((*(buf1+0))+val12);\n    }\n    *(((device float*)(val0))+0) = (*(buf0+0));\n    *(((device float*)(val10))+0) = (*(buf1+0));\n  }\n}"
215 Ops.PROGRAM dtypes.void [212, 213, 214] ProgramInfo(local_size=(16, 1, 1), params=(%17, %2, %110), globals=(0, 1, 2), outs=(1, 2), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
216 Ops.SINK dtypes.void [119, 215]

