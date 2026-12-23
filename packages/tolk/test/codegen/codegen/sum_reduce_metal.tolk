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
134 Ops.IF dtypes.void [10]
135 Ops.ENDIF dtypes.void [134]
136 Ops.SINK dtypes.void [135] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=512, lds=2176, mem=1028), optimized=True)
137 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
138 Ops.BITCAST dtypes.u64 [137] dtypes.u64
139 Ops.INDEX dtypes.u64 [138, 11]
140 Ops.LOAD dtypes.u64 [139]
141 Ops.INDEX dtypes.u64 [138, 7]
142 Ops.LOAD dtypes.u64 [141]
143 Ops.REFPARAM dtypes.f32 [15, 142] ParamArg(slot=0, dtype=dtypes.f32)
144 Ops.INDEX dtypes.f32 [143, 4]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.INDEX dtypes.f32 [143, 19]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.INDEX dtypes.f32 [143, 25]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.INDEX dtypes.f32 [143, 31]
151 Ops.LOAD dtypes.f32 [150]
152 Ops.INDEX dtypes.f32 [143, 37]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.INDEX dtypes.f32 [143, 43]
155 Ops.LOAD dtypes.f32 [154]
156 Ops.INDEX dtypes.f32 [143, 49]
157 Ops.LOAD dtypes.f32 [156]
158 Ops.INDEX dtypes.f32 [143, 55]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.INDEX dtypes.f32 [143, 61]
161 Ops.LOAD dtypes.f32 [160]
162 Ops.INDEX dtypes.f32 [143, 67]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.INDEX dtypes.f32 [143, 73]
165 Ops.LOAD dtypes.f32 [164]
166 Ops.INDEX dtypes.f32 [143, 79]
167 Ops.LOAD dtypes.f32 [166]
168 Ops.INDEX dtypes.f32 [143, 85]
169 Ops.LOAD dtypes.f32 [168]
170 Ops.INDEX dtypes.f32 [143, 91]
171 Ops.LOAD dtypes.f32 [170]
172 Ops.INDEX dtypes.f32 [143, 97]
173 Ops.LOAD dtypes.f32 [172]
174 Ops.INDEX dtypes.f32 [143, 103]
175 Ops.LOAD dtypes.f32 [174]
176 Ops.REFPARAM dtypes.f32 [0, 140] ParamArg(slot=1, dtype=dtypes.f32)
177 Ops.AFTER dtypes.f32 [176, 4]
178 Ops.INDEX dtypes.f32 [177, 7]
179 Ops.ADD dtypes.f32 [145, 147]
180 Ops.ADD dtypes.f32 [179, 149]
181 Ops.ADD dtypes.f32 [180, 151]
182 Ops.ADD dtypes.f32 [181, 153]
183 Ops.ADD dtypes.f32 [182, 155]
184 Ops.ADD dtypes.f32 [183, 157]
185 Ops.ADD dtypes.f32 [184, 159]
186 Ops.ADD dtypes.f32 [185, 161]
187 Ops.ADD dtypes.f32 [186, 163]
188 Ops.ADD dtypes.f32 [187, 165]
189 Ops.ADD dtypes.f32 [188, 167]
190 Ops.ADD dtypes.f32 [189, 169]
191 Ops.ADD dtypes.f32 [190, 171]
192 Ops.ADD dtypes.f32 [191, 173]
193 Ops.ADD dtypes.f32 [192, 175]
194 Ops.STORE dtypes.void [14, 193]
195 Ops.BARRIER dtypes.void [194]
196 Ops.AFTER dtypes.f32 [13, 195]
197 Ops.AFTER dtypes.i32 [7, 134]
198 Ops.AFTER dtypes.f32 [9, 197]
199 Ops.INDEX dtypes.f32 [198, 7]
200 Ops.AFTER dtypes.i32 [3, 197]
201 Ops.AFTER dtypes.i32 [200, 197]
202 Ops.STORE dtypes.void [199, 114]
203 Ops.RANGE dtypes.i32 [201] (AxisType.WEAK, 101)
204 Ops.AFTER dtypes.f32 [9, 202, 203]
205 Ops.INDEX dtypes.f32 [204, 7]
206 Ops.LOAD dtypes.f32 [205]
207 Ops.INDEX dtypes.f32 [196, 203]
208 Ops.LOAD dtypes.f32 [207]
209 Ops.ADD dtypes.f32 [206, 208]
210 Ops.STORE dtypes.void [205, 209]
211 Ops.END dtypes.void [210, 203]
212 Ops.AFTER dtypes.f32 [9, 211]
213 Ops.INDEX dtypes.f32 [212, 7]
214 Ops.LOAD dtypes.f32 [213]
215 Ops.STORE dtypes.void [178, 214]
216 Ops.LINEAR dtypes.void [2, 137, 0, 9, 13, 138, 11, 139, 140, 6, 7, 141, 142, 3, 4, 15, 143, 144, 145, 19, 146, 147, 23, 24, 25, 148, 149, 29, 30, 31, 150, 151, 35, 36, 37, 152, 153, 41, 42, 43, 154, 155, 47, 48, 49, 156, 157, 53, 54, 55, 158, 159, 59, 60, 61, 160, 161, 65, 66, 67, 162, 163, 71, 72, 73, 164, 165, 77, 78, 79, 166, 167, 83, 84, 85, 168, 169, 89, 90, 91, 170, 171, 95, 96, 97, 172, 173, 101, 102, 103, 174, 175, 176, 177, 178, 10, 14, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 113, 114, 196, 6, 7, 134, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 135, 136]
217 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void sum_reduce(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  float val2 = (*(((device float*)(val1))+lidx0));\n  float val3 = (*(((device float*)(val1))+(lidx0+16)));\n  float val4 = (*(((device float*)(val1))+(lidx0+32)));\n  float val5 = (*(((device float*)(val1))+(lidx0+48)));\n  float val6 = (*(((device float*)(val1))+(lidx0+64)));\n  float val7 = (*(((device float*)(val1))+(lidx0+80)));\n  float val8 = (*(((device float*)(val1))+(lidx0+96)));\n  float val9 = (*(((device float*)(val1))+(lidx0+112)));\n  float val10 = (*(((device float*)(val1))+(lidx0+128)));\n  float val11 = (*(((device float*)(val1))+(lidx0+144)));\n  float val12 = (*(((device float*)(val1))+(lidx0+160)));\n  float val13 = (*(((device float*)(val1))+(lidx0+176)));\n  float val14 = (*(((device float*)(val1))+(lidx0+192)));\n  float val15 = (*(((device float*)(val1))+(lidx0+208)));\n  float val16 = (*(((device float*)(val1))+(lidx0+224)));\n  float val17 = (*(((device float*)(val1))+(lidx0+240)));\n  *(buf1+lidx0) = (val2+val3+val4+val5+val6+val7+val8+val9+val10+val11+val12+val13+val14+val15+val16+val17);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val18 = (*(buf1+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val18);\n    }\n    *(((device float*)(val0))+0) = (*(buf0+0));\n  }\n}"
218 Ops.PROGRAM dtypes.void [136, 216, 217] ProgramInfo(local_size=(16, 1, 1), params=(%16, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
219 Ops.SINK dtypes.void [133, 218]

