# tolk D89 D563 D735 golden=ee333d4528a5da30fffad05bc198a16d
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
10 Ops.CMPEQ dtypes.bool [4, 7]
11 Ops.CAST dtypes.i32 [0] dtypes.i32
12 Ops.WHERE dtypes.i32 [10, 11, 7]
13 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
14 Ops.INDEX dtypes.f32 [13, 4]
15 Ops.CONST dtypes.weakint [] 256
16 Ops.PARAM dtypes.f32 [15] ParamArg(slot=0, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.LOAD dtypes.f32 [17]
19 Ops.ADD dtypes.i32 [4, 3]
20 Ops.INDEX dtypes.f32 [16, 19]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.ADD dtypes.f32 [18, 21]
23 Ops.CONST dtypes.weakint [] 32
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.ADD dtypes.i32 [4, 24]
26 Ops.INDEX dtypes.f32 [16, 25]
27 Ops.LOAD dtypes.f32 [26]
28 Ops.ADD dtypes.f32 [22, 27]
29 Ops.CONST dtypes.weakint [] 48
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.ADD dtypes.i32 [4, 30]
32 Ops.INDEX dtypes.f32 [16, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.ADD dtypes.f32 [28, 33]
35 Ops.CONST dtypes.weakint [] 64
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.ADD dtypes.i32 [4, 36]
38 Ops.INDEX dtypes.f32 [16, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.ADD dtypes.f32 [34, 39]
41 Ops.CONST dtypes.weakint [] 80
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.ADD dtypes.i32 [4, 42]
44 Ops.INDEX dtypes.f32 [16, 43]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.ADD dtypes.f32 [40, 45]
47 Ops.CONST dtypes.weakint [] 96
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.ADD dtypes.i32 [4, 48]
50 Ops.INDEX dtypes.f32 [16, 49]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.ADD dtypes.f32 [46, 51]
53 Ops.CONST dtypes.weakint [] 112
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.ADD dtypes.i32 [4, 54]
56 Ops.INDEX dtypes.f32 [16, 55]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.ADD dtypes.f32 [52, 57]
59 Ops.CONST dtypes.weakint [] 128
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.ADD dtypes.i32 [4, 60]
62 Ops.INDEX dtypes.f32 [16, 61]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.ADD dtypes.f32 [58, 63]
65 Ops.CONST dtypes.weakint [] 144
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.ADD dtypes.i32 [4, 66]
68 Ops.INDEX dtypes.f32 [16, 67]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.ADD dtypes.f32 [64, 69]
71 Ops.CONST dtypes.weakint [] 160
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.ADD dtypes.i32 [4, 72]
74 Ops.INDEX dtypes.f32 [16, 73]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.ADD dtypes.f32 [70, 75]
77 Ops.CONST dtypes.weakint [] 176
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.ADD dtypes.i32 [4, 78]
80 Ops.INDEX dtypes.f32 [16, 79]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.ADD dtypes.f32 [76, 81]
83 Ops.CONST dtypes.weakint [] 192
84 Ops.CAST dtypes.i32 [83] dtypes.i32
85 Ops.ADD dtypes.i32 [4, 84]
86 Ops.INDEX dtypes.f32 [16, 85]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.ADD dtypes.f32 [82, 87]
89 Ops.CONST dtypes.weakint [] 208
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.ADD dtypes.i32 [4, 90]
92 Ops.INDEX dtypes.f32 [16, 91]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.ADD dtypes.f32 [88, 93]
95 Ops.CONST dtypes.weakint [] 224
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.ADD dtypes.i32 [4, 96]
98 Ops.INDEX dtypes.f32 [16, 97]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.ADD dtypes.f32 [94, 99]
101 Ops.CONST dtypes.weakint [] 240
102 Ops.CAST dtypes.i32 [101] dtypes.i32
103 Ops.ADD dtypes.i32 [4, 102]
104 Ops.INDEX dtypes.f32 [16, 103]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.ADD dtypes.f32 [100, 105]
107 Ops.STORE dtypes.void [14, 106]
108 Ops.BARRIER dtypes.void [107]
109 Ops.AFTER dtypes.i32 [12, 4, 108]
110 Ops.RANGE dtypes.i32 [109] (AxisType.LOOP, 102)
111 Ops.AFTER dtypes.f32 [9, 110]
112 Ops.INDEX dtypes.f32 [111, 7]
113 Ops.CONST dtypes.weakfloat [] 0.0
114 Ops.CAST dtypes.f32 [113] dtypes.f32
115 Ops.STORE dtypes.void [112, 114]
116 Ops.AFTER dtypes.i32 [3, 110]
117 Ops.AFTER dtypes.i32 [116, 110]
118 Ops.RANGE dtypes.i32 [117] (AxisType.WEAK, 101)
119 Ops.AFTER dtypes.f32 [9, 115, 118]
120 Ops.INDEX dtypes.f32 [119, 7]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.AFTER dtypes.f32 [13, 108]
123 Ops.INDEX dtypes.f32 [122, 118]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.ADD dtypes.f32 [121, 124]
126 Ops.STORE dtypes.void [120, 125]
127 Ops.END dtypes.void [126, 118]
128 Ops.AFTER dtypes.f32 [9, 127]
129 Ops.INDEX dtypes.f32 [128, 7]
130 Ops.LOAD dtypes.f32 [129]
131 Ops.STORE dtypes.void [8, 130]
132 Ops.END dtypes.void [131, 110]
133 Ops.SINK dtypes.void [132] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
134 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
135 Ops.BITCAST dtypes.u64 [134] dtypes.u64
136 Ops.INDEX dtypes.u64 [135, 11]
137 Ops.LOAD dtypes.u64 [136]
138 Ops.REFPARAM dtypes.f32 [0, 137] ParamArg(slot=1, dtype=dtypes.f32)
139 Ops.AFTER dtypes.f32 [138, 4]
140 Ops.INDEX dtypes.f32 [139, 7]
141 Ops.INDEX dtypes.u64 [135, 7]
142 Ops.LOAD dtypes.u64 [141]
143 Ops.REFPARAM dtypes.f32 [15, 142] ParamArg(slot=0, dtype=dtypes.f32)
144 Ops.INDEX dtypes.f32 [143, 4]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.INDEX dtypes.f32 [143, 19]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.ADD dtypes.f32 [145, 147]
149 Ops.INDEX dtypes.f32 [143, 25]
150 Ops.LOAD dtypes.f32 [149]
151 Ops.ADD dtypes.f32 [148, 150]
152 Ops.INDEX dtypes.f32 [143, 31]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.ADD dtypes.f32 [151, 153]
155 Ops.INDEX dtypes.f32 [143, 37]
156 Ops.LOAD dtypes.f32 [155]
157 Ops.ADD dtypes.f32 [154, 156]
158 Ops.INDEX dtypes.f32 [143, 43]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.ADD dtypes.f32 [157, 159]
161 Ops.INDEX dtypes.f32 [143, 49]
162 Ops.LOAD dtypes.f32 [161]
163 Ops.ADD dtypes.f32 [160, 162]
164 Ops.INDEX dtypes.f32 [143, 55]
165 Ops.LOAD dtypes.f32 [164]
166 Ops.ADD dtypes.f32 [163, 165]
167 Ops.INDEX dtypes.f32 [143, 61]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.ADD dtypes.f32 [166, 168]
170 Ops.INDEX dtypes.f32 [143, 67]
171 Ops.LOAD dtypes.f32 [170]
172 Ops.ADD dtypes.f32 [169, 171]
173 Ops.INDEX dtypes.f32 [143, 73]
174 Ops.LOAD dtypes.f32 [173]
175 Ops.ADD dtypes.f32 [172, 174]
176 Ops.INDEX dtypes.f32 [143, 79]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.ADD dtypes.f32 [175, 177]
179 Ops.INDEX dtypes.f32 [143, 85]
180 Ops.LOAD dtypes.f32 [179]
181 Ops.ADD dtypes.f32 [178, 180]
182 Ops.INDEX dtypes.f32 [143, 91]
183 Ops.LOAD dtypes.f32 [182]
184 Ops.ADD dtypes.f32 [181, 183]
185 Ops.INDEX dtypes.f32 [143, 97]
186 Ops.LOAD dtypes.f32 [185]
187 Ops.ADD dtypes.f32 [184, 186]
188 Ops.INDEX dtypes.f32 [143, 103]
189 Ops.LOAD dtypes.f32 [188]
190 Ops.ADD dtypes.f32 [187, 189]
191 Ops.STORE dtypes.void [14, 190]
192 Ops.BARRIER dtypes.void [191]
193 Ops.AFTER dtypes.i32 [12, 4, 192]
194 Ops.RANGE dtypes.i32 [193] (AxisType.LOOP, 102)
195 Ops.AFTER dtypes.f32 [9, 194]
196 Ops.INDEX dtypes.f32 [195, 7]
197 Ops.STORE dtypes.void [196, 114]
198 Ops.AFTER dtypes.i32 [3, 194]
199 Ops.AFTER dtypes.i32 [198, 194]
200 Ops.RANGE dtypes.i32 [199] (AxisType.WEAK, 101)
201 Ops.AFTER dtypes.f32 [9, 197, 200]
202 Ops.INDEX dtypes.f32 [201, 7]
203 Ops.LOAD dtypes.f32 [202]
204 Ops.AFTER dtypes.f32 [13, 192]
205 Ops.INDEX dtypes.f32 [204, 200]
206 Ops.LOAD dtypes.f32 [205]
207 Ops.ADD dtypes.f32 [203, 206]
208 Ops.STORE dtypes.void [202, 207]
209 Ops.END dtypes.void [208, 200]
210 Ops.AFTER dtypes.f32 [9, 209]
211 Ops.INDEX dtypes.f32 [210, 7]
212 Ops.LOAD dtypes.f32 [211]
213 Ops.STORE dtypes.void [140, 212]
214 Ops.END dtypes.void [213, 194]
215 Ops.SINK dtypes.void [214] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=528, lds=2176, mem=1028), optimized=True)
216 Ops.LINEAR dtypes.void [2, 134, 0, 9, 13, 135, 11, 136, 137, 6, 7, 141, 142, 3, 4, 15, 143, 144, 145, 19, 146, 147, 23, 24, 25, 149, 150, 29, 30, 31, 152, 153, 35, 36, 37, 155, 156, 41, 42, 43, 158, 159, 47, 48, 49, 161, 162, 53, 54, 55, 164, 165, 59, 60, 61, 167, 168, 65, 66, 67, 170, 171, 71, 72, 73, 173, 174, 77, 78, 79, 176, 177, 83, 84, 85, 179, 180, 89, 90, 91, 182, 183, 95, 96, 97, 185, 186, 101, 102, 103, 188, 189, 138, 139, 140, 10, 12, 14, 148, 151, 154, 157, 160, 163, 166, 169, 172, 175, 178, 181, 184, 187, 190, 191, 192, 193, 113, 114, 204, 194, 195, 196, 198, 199, 197, 200, 201, 202, 203, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215]
217 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void sum_reduce(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  float val2 = (*(((device float*)(val1))+lidx0));\n  float val3 = (*(((device float*)(val1))+(lidx0+16)));\n  float val4 = (*(((device float*)(val1))+(lidx0+32)));\n  float val5 = (*(((device float*)(val1))+(lidx0+48)));\n  float val6 = (*(((device float*)(val1))+(lidx0+64)));\n  float val7 = (*(((device float*)(val1))+(lidx0+80)));\n  float val8 = (*(((device float*)(val1))+(lidx0+96)));\n  float val9 = (*(((device float*)(val1))+(lidx0+112)));\n  float val10 = (*(((device float*)(val1))+(lidx0+128)));\n  float val11 = (*(((device float*)(val1))+(lidx0+144)));\n  float val12 = (*(((device float*)(val1))+(lidx0+160)));\n  float val13 = (*(((device float*)(val1))+(lidx0+176)));\n  float val14 = (*(((device float*)(val1))+(lidx0+192)));\n  float val15 = (*(((device float*)(val1))+(lidx0+208)));\n  float val16 = (*(((device float*)(val1))+(lidx0+224)));\n  float val17 = (*(((device float*)(val1))+(lidx0+240)));\n  int alu0 = ((lidx0==0)?1:0);\n  *(buf1+lidx0) = (val2+val3+val4+val5+val6+val7+val8+val9+val10+val11+val12+val13+val14+val15+val16+val17);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx102 = 0; Lidx102 < alu0; Lidx102++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val18 = (*(buf1+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val18);\n    }\n    *(((device float*)(val0))+0) = (*(buf0+0));\n  }\n}"
218 Ops.PROGRAM dtypes.void [215, 216, 217] ProgramInfo(local_size=(16, 1, 1), params=(%16, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
219 Ops.SINK dtypes.void [133, 218]

