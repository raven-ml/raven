# tolk D89 D735 golden=ee333d4528a5da30fffad05bc198a16d
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 16
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 101)
13 Ops.AFTER dtypes.f32 [5, 9, 12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.SPECIAL dtypes.i32 [11] "lidx0"
18 Ops.INDEX dtypes.f32 [16, 17]
19 Ops.CONST dtypes.weakint [] 256
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=0, dtype=dtypes.f32)
21 Ops.INDEX dtypes.f32 [20, 17]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.ADD dtypes.i32 [17, 11]
24 Ops.INDEX dtypes.f32 [20, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.ADD dtypes.f32 [22, 25]
27 Ops.CONST dtypes.weakint [] 32
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.ADD dtypes.i32 [17, 28]
30 Ops.INDEX dtypes.f32 [20, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.ADD dtypes.f32 [26, 31]
33 Ops.CONST dtypes.weakint [] 48
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.ADD dtypes.i32 [17, 34]
36 Ops.INDEX dtypes.f32 [20, 35]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.ADD dtypes.f32 [32, 37]
39 Ops.CONST dtypes.weakint [] 64
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [17, 40]
42 Ops.INDEX dtypes.f32 [20, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.ADD dtypes.f32 [38, 43]
45 Ops.CONST dtypes.weakint [] 80
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.ADD dtypes.i32 [17, 46]
48 Ops.INDEX dtypes.f32 [20, 47]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.ADD dtypes.f32 [44, 49]
51 Ops.CONST dtypes.weakint [] 96
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.ADD dtypes.i32 [17, 52]
54 Ops.INDEX dtypes.f32 [20, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.ADD dtypes.f32 [50, 55]
57 Ops.CONST dtypes.weakint [] 112
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.ADD dtypes.i32 [17, 58]
60 Ops.INDEX dtypes.f32 [20, 59]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.ADD dtypes.f32 [56, 61]
63 Ops.CONST dtypes.weakint [] 128
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.ADD dtypes.i32 [17, 64]
66 Ops.INDEX dtypes.f32 [20, 65]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.ADD dtypes.f32 [62, 67]
69 Ops.CONST dtypes.weakint [] 144
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.ADD dtypes.i32 [17, 70]
72 Ops.INDEX dtypes.f32 [20, 71]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.ADD dtypes.f32 [68, 73]
75 Ops.CONST dtypes.weakint [] 160
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.ADD dtypes.i32 [17, 76]
78 Ops.INDEX dtypes.f32 [20, 77]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.ADD dtypes.f32 [74, 79]
81 Ops.CONST dtypes.weakint [] 176
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.ADD dtypes.i32 [17, 82]
84 Ops.INDEX dtypes.f32 [20, 83]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.ADD dtypes.f32 [80, 85]
87 Ops.CONST dtypes.weakint [] 192
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.ADD dtypes.i32 [17, 88]
90 Ops.INDEX dtypes.f32 [20, 89]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.ADD dtypes.f32 [86, 91]
93 Ops.CONST dtypes.weakint [] 208
94 Ops.CAST dtypes.i32 [93] dtypes.i32
95 Ops.ADD dtypes.i32 [17, 94]
96 Ops.INDEX dtypes.f32 [20, 95]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.ADD dtypes.f32 [92, 97]
99 Ops.CONST dtypes.weakint [] 224
100 Ops.CAST dtypes.i32 [99] dtypes.i32
101 Ops.ADD dtypes.i32 [17, 100]
102 Ops.INDEX dtypes.f32 [20, 101]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.ADD dtypes.f32 [98, 103]
105 Ops.CONST dtypes.weakint [] 240
106 Ops.CAST dtypes.i32 [105] dtypes.i32
107 Ops.ADD dtypes.i32 [17, 106]
108 Ops.INDEX dtypes.f32 [20, 107]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.ADD dtypes.f32 [104, 109]
111 Ops.STORE dtypes.void [18, 110]
112 Ops.BARRIER dtypes.void [111]
113 Ops.AFTER dtypes.f32 [16, 112]
114 Ops.INDEX dtypes.f32 [113, 12]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.ADD dtypes.f32 [15, 115]
117 Ops.STORE dtypes.void [14, 116]
118 Ops.END dtypes.void [117, 12]
119 Ops.AFTER dtypes.f32 [5, 118]
120 Ops.INDEX dtypes.f32 [119, 3]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.CMPEQ dtypes.bool [17, 3]
123 Ops.STORE dtypes.void [4, 121, 122]
124 Ops.SINK dtypes.void [123] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
125 Ops.PARAM dtypes.u8 [10] ParamArg(slot=0, dtype=dtypes.u8, name="args")
126 Ops.BITCAST dtypes.u64 [125] dtypes.u64
127 Ops.CAST dtypes.i32 [0] dtypes.i32
128 Ops.INDEX dtypes.u64 [126, 127]
129 Ops.LOAD dtypes.u64 [128]
130 Ops.REFPARAM dtypes.f32 [0, 129] ParamArg(slot=1, dtype=dtypes.f32)
131 Ops.INDEX dtypes.f32 [130, 3]
132 Ops.INDEX dtypes.u64 [126, 3]
133 Ops.LOAD dtypes.u64 [132]
134 Ops.REFPARAM dtypes.f32 [19, 133] ParamArg(slot=0, dtype=dtypes.f32)
135 Ops.INDEX dtypes.f32 [134, 17]
136 Ops.LOAD dtypes.f32 [135]
137 Ops.INDEX dtypes.f32 [134, 23]
138 Ops.LOAD dtypes.f32 [137]
139 Ops.ADD dtypes.f32 [136, 138]
140 Ops.INDEX dtypes.f32 [134, 29]
141 Ops.LOAD dtypes.f32 [140]
142 Ops.ADD dtypes.f32 [139, 141]
143 Ops.INDEX dtypes.f32 [134, 35]
144 Ops.LOAD dtypes.f32 [143]
145 Ops.ADD dtypes.f32 [142, 144]
146 Ops.INDEX dtypes.f32 [134, 41]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.ADD dtypes.f32 [145, 147]
149 Ops.INDEX dtypes.f32 [134, 47]
150 Ops.LOAD dtypes.f32 [149]
151 Ops.ADD dtypes.f32 [148, 150]
152 Ops.INDEX dtypes.f32 [134, 53]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.ADD dtypes.f32 [151, 153]
155 Ops.INDEX dtypes.f32 [134, 59]
156 Ops.LOAD dtypes.f32 [155]
157 Ops.ADD dtypes.f32 [154, 156]
158 Ops.INDEX dtypes.f32 [134, 65]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.ADD dtypes.f32 [157, 159]
161 Ops.INDEX dtypes.f32 [134, 71]
162 Ops.LOAD dtypes.f32 [161]
163 Ops.ADD dtypes.f32 [160, 162]
164 Ops.INDEX dtypes.f32 [134, 77]
165 Ops.LOAD dtypes.f32 [164]
166 Ops.ADD dtypes.f32 [163, 165]
167 Ops.INDEX dtypes.f32 [134, 83]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.ADD dtypes.f32 [166, 168]
170 Ops.INDEX dtypes.f32 [134, 89]
171 Ops.LOAD dtypes.f32 [170]
172 Ops.ADD dtypes.f32 [169, 171]
173 Ops.INDEX dtypes.f32 [134, 95]
174 Ops.LOAD dtypes.f32 [173]
175 Ops.ADD dtypes.f32 [172, 174]
176 Ops.INDEX dtypes.f32 [134, 101]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.ADD dtypes.f32 [175, 177]
179 Ops.INDEX dtypes.f32 [134, 107]
180 Ops.LOAD dtypes.f32 [179]
181 Ops.ADD dtypes.f32 [178, 180]
182 Ops.STORE dtypes.void [18, 181]
183 Ops.BARRIER dtypes.void [182]
184 Ops.AFTER dtypes.f32 [16, 183]
185 Ops.INDEX dtypes.f32 [184, 12]
186 Ops.LOAD dtypes.f32 [185]
187 Ops.ADD dtypes.f32 [15, 186]
188 Ops.STORE dtypes.void [14, 187]
189 Ops.END dtypes.void [188, 12]
190 Ops.AFTER dtypes.f32 [5, 189]
191 Ops.INDEX dtypes.f32 [190, 3]
192 Ops.LOAD dtypes.f32 [191]
193 Ops.STORE dtypes.void [131, 192]
194 Ops.SINK dtypes.void [193] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=512, lds=2176, mem=1028), optimized=True)
195 Ops.IF dtypes.void [122, 131]
196 Ops.ENDIF dtypes.void [195]
197 Ops.LINEAR dtypes.void [10, 125, 0, 5, 16, 126, 2, 3, 132, 133, 11, 17, 19, 134, 135, 136, 23, 137, 138, 27, 28, 29, 140, 141, 33, 34, 35, 143, 144, 39, 40, 41, 146, 147, 45, 46, 47, 149, 150, 51, 52, 53, 152, 153, 57, 58, 59, 155, 156, 63, 64, 65, 158, 159, 69, 70, 71, 161, 162, 75, 76, 77, 164, 165, 81, 82, 83, 167, 168, 87, 88, 89, 170, 171, 93, 94, 95, 173, 174, 99, 100, 101, 176, 177, 105, 106, 107, 179, 180, 6, 7, 8, 18, 139, 142, 145, 148, 151, 154, 157, 160, 163, 166, 169, 172, 175, 178, 181, 182, 183, 184, 9, 12, 13, 14, 15, 185, 186, 187, 188, 189, 127, 128, 129, 190, 191, 192, 130, 131, 122, 195, 193, 196, 194]
198 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void sum_reduce(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  float val1 = (*(((device float*)(val0))+lidx0));\n  float val2 = (*(((device float*)(val0))+(lidx0+16)));\n  float val3 = (*(((device float*)(val0))+(lidx0+32)));\n  float val4 = (*(((device float*)(val0))+(lidx0+48)));\n  float val5 = (*(((device float*)(val0))+(lidx0+64)));\n  float val6 = (*(((device float*)(val0))+(lidx0+80)));\n  float val7 = (*(((device float*)(val0))+(lidx0+96)));\n  float val8 = (*(((device float*)(val0))+(lidx0+112)));\n  float val9 = (*(((device float*)(val0))+(lidx0+128)));\n  float val10 = (*(((device float*)(val0))+(lidx0+144)));\n  float val11 = (*(((device float*)(val0))+(lidx0+160)));\n  float val12 = (*(((device float*)(val0))+(lidx0+176)));\n  float val13 = (*(((device float*)(val0))+(lidx0+192)));\n  float val14 = (*(((device float*)(val0))+(lidx0+208)));\n  float val15 = (*(((device float*)(val0))+(lidx0+224)));\n  float val16 = (*(((device float*)(val0))+(lidx0+240)));\n  *(buf1+lidx0) = (val1+val2+val3+val4+val5+val6+val7+val8+val9+val10+val11+val12+val13+val14+val15+val16);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val17 = (*(buf1+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val17);\n  }\n  unsigned long val18 = (*(((device unsigned long*)(args_16))+1));\n  if ((lidx0==0)) {\n    *(((device float*)(val18))+0) = (*(buf0+0));\n  }\n}"
199 Ops.PROGRAM dtypes.void [194, 197, 198] ProgramInfo(local_size=(16, 1, 1), params=(%20, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
200 Ops.SINK dtypes.void [124, 199]

