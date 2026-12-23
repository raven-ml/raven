# tolk D25 D89 D735 golden=d64c5be43d770a45ace3904947a7553b
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.STACK dtypes.void []
7 Ops.INDEX dtypes.f32 [5, 3]
8 Ops.CONST dtypes.weakfloat [] 0.0
9 Ops.CAST dtypes.f32 [8] dtypes.f32
10 Ops.STORE dtypes.void [7, 9]
11 Ops.CONST dtypes.weakint [] 16
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.RANGE dtypes.i32 [12] (AxisType.WEAK, 101)
14 Ops.AFTER dtypes.f32 [5, 10, 13]
15 Ops.INDEX dtypes.f32 [14, 3]
16 Ops.LOAD dtypes.f32 [15]
17 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
18 Ops.SPECIAL dtypes.i32 [12] "lidx0"
19 Ops.INDEX dtypes.f32 [17, 18]
20 Ops.CONST dtypes.weakint [] 128
21 Ops.PARAM dtypes.f32 [20] ParamArg(slot=0, dtype=dtypes.f32)
22 Ops.INDEX dtypes.f32 [21, 18]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.ADD dtypes.i32 [18, 12]
25 Ops.INDEX dtypes.f32 [21, 24]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.ADD dtypes.f32 [23, 26]
28 Ops.CONST dtypes.weakint [] 32
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.ADD dtypes.i32 [18, 29]
31 Ops.INDEX dtypes.f32 [21, 30]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.ADD dtypes.f32 [27, 32]
34 Ops.CONST dtypes.weakint [] 48
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.ADD dtypes.i32 [18, 35]
37 Ops.INDEX dtypes.f32 [21, 36]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.ADD dtypes.f32 [33, 38]
40 Ops.CONST dtypes.weakint [] 64
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.ADD dtypes.i32 [18, 41]
43 Ops.INDEX dtypes.f32 [21, 42]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.ADD dtypes.f32 [39, 44]
46 Ops.CONST dtypes.weakint [] 80
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.ADD dtypes.i32 [18, 47]
49 Ops.INDEX dtypes.f32 [21, 48]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.ADD dtypes.f32 [45, 50]
52 Ops.CONST dtypes.weakint [] 96
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.ADD dtypes.i32 [18, 53]
55 Ops.INDEX dtypes.f32 [21, 54]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.ADD dtypes.f32 [51, 56]
58 Ops.CONST dtypes.weakint [] 112
59 Ops.CAST dtypes.i32 [58] dtypes.i32
60 Ops.ADD dtypes.i32 [18, 59]
61 Ops.INDEX dtypes.f32 [21, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.ADD dtypes.f32 [57, 62]
64 Ops.STORE dtypes.void [19, 63]
65 Ops.BARRIER dtypes.void [64]
66 Ops.AFTER dtypes.f32 [17, 65]
67 Ops.INDEX dtypes.f32 [66, 13]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.ADD dtypes.f32 [16, 68]
70 Ops.STORE dtypes.void [15, 69]
71 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
72 Ops.INDEX dtypes.f32 [71, 3]
73 Ops.STORE dtypes.void [72, 9]
74 Ops.AFTER dtypes.f32 [71, 73, 13]
75 Ops.INDEX dtypes.f32 [74, 3]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
78 Ops.INDEX dtypes.f32 [77, 18]
79 Ops.MUL dtypes.f32 [23, 23]
80 Ops.MULACC dtypes.f32 [26, 26, 79]
81 Ops.MULACC dtypes.f32 [32, 32, 80]
82 Ops.MULACC dtypes.f32 [38, 38, 81]
83 Ops.MULACC dtypes.f32 [44, 44, 82]
84 Ops.MULACC dtypes.f32 [50, 50, 83]
85 Ops.MULACC dtypes.f32 [56, 56, 84]
86 Ops.MULACC dtypes.f32 [62, 62, 85]
87 Ops.STORE dtypes.void [78, 86]
88 Ops.BARRIER dtypes.void [87]
89 Ops.AFTER dtypes.f32 [77, 88]
90 Ops.INDEX dtypes.f32 [89, 13]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.ADD dtypes.f32 [76, 91]
93 Ops.STORE dtypes.void [75, 92]
94 Ops.AFTER dtypes.void [6, 70, 93]
95 Ops.END dtypes.void [94, 13]
96 Ops.AFTER dtypes.f32 [5, 95]
97 Ops.INDEX dtypes.f32 [96, 3]
98 Ops.LOAD dtypes.f32 [97]
99 Ops.CMPEQ dtypes.bool [18, 3]
100 Ops.STORE dtypes.void [4, 98, 99]
101 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
102 Ops.INDEX dtypes.f32 [101, 3]
103 Ops.AFTER dtypes.f32 [71, 95]
104 Ops.INDEX dtypes.f32 [103, 3]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.STORE dtypes.void [102, 105, 99]
107 Ops.SINK dtypes.void [100, 106] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
108 Ops.CONST dtypes.weakint [] 24
109 Ops.PARAM dtypes.u8 [108] ParamArg(slot=0, dtype=dtypes.u8, name="args")
110 Ops.BITCAST dtypes.u64 [109] dtypes.u64
111 Ops.CAST dtypes.i32 [0] dtypes.i32
112 Ops.INDEX dtypes.u64 [110, 111]
113 Ops.LOAD dtypes.u64 [112]
114 Ops.REFPARAM dtypes.f32 [0, 113] ParamArg(slot=1, dtype=dtypes.f32)
115 Ops.INDEX dtypes.f32 [114, 3]
116 Ops.INDEX dtypes.u64 [110, 3]
117 Ops.LOAD dtypes.u64 [116]
118 Ops.REFPARAM dtypes.f32 [20, 117] ParamArg(slot=0, dtype=dtypes.f32)
119 Ops.INDEX dtypes.f32 [118, 18]
120 Ops.LOAD dtypes.f32 [119]
121 Ops.INDEX dtypes.f32 [118, 24]
122 Ops.LOAD dtypes.f32 [121]
123 Ops.ADD dtypes.f32 [120, 122]
124 Ops.INDEX dtypes.f32 [118, 30]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.ADD dtypes.f32 [123, 125]
127 Ops.INDEX dtypes.f32 [118, 36]
128 Ops.LOAD dtypes.f32 [127]
129 Ops.ADD dtypes.f32 [126, 128]
130 Ops.INDEX dtypes.f32 [118, 42]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.ADD dtypes.f32 [129, 131]
133 Ops.INDEX dtypes.f32 [118, 48]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.ADD dtypes.f32 [132, 134]
136 Ops.INDEX dtypes.f32 [118, 54]
137 Ops.LOAD dtypes.f32 [136]
138 Ops.ADD dtypes.f32 [135, 137]
139 Ops.INDEX dtypes.f32 [118, 60]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.ADD dtypes.f32 [138, 140]
142 Ops.STORE dtypes.void [19, 141]
143 Ops.BARRIER dtypes.void [142]
144 Ops.AFTER dtypes.f32 [17, 143]
145 Ops.INDEX dtypes.f32 [144, 13]
146 Ops.LOAD dtypes.f32 [145]
147 Ops.ADD dtypes.f32 [16, 146]
148 Ops.STORE dtypes.void [15, 147]
149 Ops.MUL dtypes.f32 [120, 120]
150 Ops.MULACC dtypes.f32 [122, 122, 149]
151 Ops.MULACC dtypes.f32 [125, 125, 150]
152 Ops.MULACC dtypes.f32 [128, 128, 151]
153 Ops.MULACC dtypes.f32 [131, 131, 152]
154 Ops.MULACC dtypes.f32 [134, 134, 153]
155 Ops.MULACC dtypes.f32 [137, 137, 154]
156 Ops.MULACC dtypes.f32 [140, 140, 155]
157 Ops.STORE dtypes.void [78, 156]
158 Ops.BARRIER dtypes.void [157]
159 Ops.AFTER dtypes.f32 [77, 158]
160 Ops.INDEX dtypes.f32 [159, 13]
161 Ops.LOAD dtypes.f32 [160]
162 Ops.ADD dtypes.f32 [76, 161]
163 Ops.STORE dtypes.void [75, 162]
164 Ops.AFTER dtypes.void [6, 148, 163]
165 Ops.END dtypes.void [164, 13]
166 Ops.AFTER dtypes.f32 [5, 165]
167 Ops.INDEX dtypes.f32 [166, 3]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.STORE dtypes.void [115, 168]
170 Ops.CONST dtypes.weakint [] 2
171 Ops.CAST dtypes.i32 [170] dtypes.i32
172 Ops.INDEX dtypes.u64 [110, 171]
173 Ops.LOAD dtypes.u64 [172]
174 Ops.REFPARAM dtypes.f32 [0, 173] ParamArg(slot=2, dtype=dtypes.f32)
175 Ops.INDEX dtypes.f32 [174, 3]
176 Ops.AFTER dtypes.f32 [71, 165]
177 Ops.INDEX dtypes.f32 [176, 3]
178 Ops.LOAD dtypes.f32 [177]
179 Ops.STORE dtypes.void [175, 178]
180 Ops.SINK dtypes.void [169, 179] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=880, lds=2816, mem=520), optimized=True)
181 Ops.IF dtypes.void [99, 115]
182 Ops.ENDIF dtypes.void [181]
183 Ops.IF dtypes.void [99, 175]
184 Ops.ENDIF dtypes.void [183]
185 Ops.LINEAR dtypes.void [108, 109, 0, 5, 71, 11, 17, 77, 110, 2, 3, 116, 117, 12, 18, 20, 118, 119, 120, 24, 121, 122, 28, 29, 30, 124, 125, 34, 35, 36, 127, 128, 40, 41, 42, 130, 131, 46, 47, 48, 133, 134, 52, 53, 54, 136, 137, 58, 59, 60, 139, 140, 6, 7, 8, 9, 19, 123, 126, 129, 132, 135, 138, 141, 142, 143, 144, 72, 78, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 10, 73, 13, 14, 15, 16, 145, 146, 74, 75, 76, 160, 161, 147, 162, 148, 163, 164, 165, 111, 112, 113, 166, 167, 168, 170, 171, 172, 173, 176, 177, 178, 114, 115, 99, 174, 175, 181, 169, 182, 183, 179, 184, 180]
186 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void parallel_reduce(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[16];\n  threadgroup __attribute__((aligned(16))) float buf3[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  int lidx0 = lid.x; /* 16 */\n  float val1 = (*(((device float*)(val0))+lidx0));\n  float val2 = (*(((device float*)(val0))+(lidx0+16)));\n  float val3 = (*(((device float*)(val0))+(lidx0+32)));\n  float val4 = (*(((device float*)(val0))+(lidx0+48)));\n  float val5 = (*(((device float*)(val0))+(lidx0+64)));\n  float val6 = (*(((device float*)(val0))+(lidx0+80)));\n  float val7 = (*(((device float*)(val0))+(lidx0+96)));\n  float val8 = (*(((device float*)(val0))+(lidx0+112)));\n  *(buf2+lidx0) = (val1+val2+val3+val4+val5+val6+val7+val8);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf3+lidx0) = fma(val8,val8,fma(val7,val7,fma(val6,val6,fma(val5,val5,fma(val4,val4,fma(val3,val3,fma(val2,val2,(val1*val1))))))));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  *(buf1+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val9 = (*(buf2+Lidx101));\n    float val10 = (*(buf3+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val9);\n    *(buf1+0) = ((*(buf1+0))+val10);\n  }\n  unsigned long val11 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val12 = (*(((device unsigned long*)(args_24))+2));\n  bool alu9 = (lidx0==0);\n  if (alu9) {\n    *(((device float*)(val11))+0) = (*(buf0+0));\n  }\n  if (alu9) {\n    *(((device float*)(val12))+0) = (*(buf1+0));\n  }\n}"
187 Ops.PROGRAM dtypes.void [180, 185, 186] ProgramInfo(local_size=(16, 1, 1), params=(%21, %1, %101), globals=(0, 1, 2), outs=(1, 2), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
188 Ops.SINK dtypes.void [107, 187]

