# tolk D25 D89 golden=e755326be7aa366e124e51aff8021cd3
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 64
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 16
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHRINK dtypes.f32 [2, 8, 10]
12 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.AFTER dtypes.f32 [12, 5]
14 Ops.CONST dtypes.weakint [] 0
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.f32 [13, 15]
17 Ops.CONST dtypes.weakfloat [] 0.0
18 Ops.CAST dtypes.f32 [17] dtypes.f32
19 Ops.STORE dtypes.void [16, 18]
20 Ops.CONST dtypes.weakint [] 1
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f32 [13, 21]
23 Ops.STORE dtypes.void [22, 18]
24 Ops.INDEX dtypes.f32 [13, 7]
25 Ops.STORE dtypes.void [24, 18]
26 Ops.CONST dtypes.weakint [] 3
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.INDEX dtypes.f32 [13, 27]
29 Ops.STORE dtypes.void [28, 18]
30 Ops.RANGE dtypes.i32 [4] (AxisType.WEAK, 0)
31 Ops.AFTER dtypes.f32 [12, 19, 23, 25, 29, 30]
32 Ops.INDEX dtypes.f32 [31, 15]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.CONST dtypes.weakint [] 4096
35 Ops.PARAM dtypes.f32 [34] ParamArg(slot=1, dtype=dtypes.f32)
36 Ops.CONST dtypes.weakint [] 8
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.SHL dtypes.i32 [5, 37]
39 Ops.SHL dtypes.i32 [30, 7]
40 Ops.ADD dtypes.i32 [38, 39]
41 Ops.SHRINK dtypes.f32 [35, 40, 10]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.INDEX dtypes.f32 [42, 27]
44 Ops.CONST dtypes.weakfloat [] 2.0
45 Ops.CAST dtypes.f32 [44] dtypes.f32
46 Ops.INDEX dtypes.f32 [42, 7]
47 Ops.INDEX dtypes.f32 [42, 21]
48 Ops.INDEX dtypes.f32 [42, 15]
49 Ops.MUL dtypes.f32 [48, 45]
50 Ops.MULACC dtypes.f32 [47, 45, 49]
51 Ops.MULACC dtypes.f32 [46, 45, 50]
52 Ops.MULACC dtypes.f32 [43, 45, 51]
53 Ops.ADD dtypes.f32 [33, 52]
54 Ops.STORE dtypes.void [32, 53]
55 Ops.INDEX dtypes.f32 [31, 21]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.CAST dtypes.i32 [1] dtypes.i32
58 Ops.ADD dtypes.i32 [40, 57]
59 Ops.SHRINK dtypes.f32 [35, 58, 10]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.INDEX dtypes.f32 [60, 27]
62 Ops.INDEX dtypes.f32 [60, 7]
63 Ops.INDEX dtypes.f32 [60, 21]
64 Ops.INDEX dtypes.f32 [60, 15]
65 Ops.MUL dtypes.f32 [64, 45]
66 Ops.MULACC dtypes.f32 [63, 45, 65]
67 Ops.MULACC dtypes.f32 [62, 45, 66]
68 Ops.MULACC dtypes.f32 [61, 45, 67]
69 Ops.ADD dtypes.f32 [56, 68]
70 Ops.STORE dtypes.void [55, 69]
71 Ops.INDEX dtypes.f32 [31, 7]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.CONST dtypes.weakint [] 128
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.ADD dtypes.i32 [40, 74]
76 Ops.SHRINK dtypes.f32 [35, 75, 10]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.INDEX dtypes.f32 [77, 27]
79 Ops.INDEX dtypes.f32 [77, 7]
80 Ops.INDEX dtypes.f32 [77, 21]
81 Ops.INDEX dtypes.f32 [77, 15]
82 Ops.MUL dtypes.f32 [81, 45]
83 Ops.MULACC dtypes.f32 [80, 45, 82]
84 Ops.MULACC dtypes.f32 [79, 45, 83]
85 Ops.MULACC dtypes.f32 [78, 45, 84]
86 Ops.ADD dtypes.f32 [72, 85]
87 Ops.STORE dtypes.void [71, 86]
88 Ops.INDEX dtypes.f32 [31, 27]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.CONST dtypes.weakint [] 192
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.ADD dtypes.i32 [40, 91]
93 Ops.SHRINK dtypes.f32 [35, 92, 10]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.INDEX dtypes.f32 [94, 27]
96 Ops.INDEX dtypes.f32 [94, 7]
97 Ops.INDEX dtypes.f32 [94, 21]
98 Ops.INDEX dtypes.f32 [94, 15]
99 Ops.MUL dtypes.f32 [98, 45]
100 Ops.MULACC dtypes.f32 [97, 45, 99]
101 Ops.MULACC dtypes.f32 [96, 45, 100]
102 Ops.MULACC dtypes.f32 [95, 45, 101]
103 Ops.ADD dtypes.f32 [89, 102]
104 Ops.STORE dtypes.void [88, 103]
105 Ops.AFTER dtypes.void [0, 54, 70, 87, 104]
106 Ops.END dtypes.void [105, 30]
107 Ops.AFTER dtypes.f32 [12, 106]
108 Ops.INDEX dtypes.f32 [107, 15]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.INDEX dtypes.f32 [107, 21]
111 Ops.LOAD dtypes.f32 [110]
112 Ops.INDEX dtypes.f32 [107, 7]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.INDEX dtypes.f32 [107, 27]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.STACK dtypes.f32 [109, 111, 113, 115]
117 Ops.STORE dtypes.void [11, 116]
118 Ops.AFTER dtypes.void [0, 117]
119 Ops.SINK dtypes.void [118] KernelInfo(name="r_16_4_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST))), optimized=True)
120 Ops.PARAM dtypes.u8 [3] ParamArg(slot=0, dtype=dtypes.u8, name="args")
121 Ops.BITCAST dtypes.u64 [120] dtypes.u64
122 Ops.INDEX dtypes.u64 [121, 15]
123 Ops.LOAD dtypes.u64 [122]
124 Ops.REFPARAM dtypes.f32 [1, 123] ParamArg(slot=0, dtype=dtypes.f32)
125 Ops.SHRINK dtypes.f32 [124, 8, 10]
126 Ops.INDEX dtypes.u64 [121, 21]
127 Ops.LOAD dtypes.u64 [126]
128 Ops.REFPARAM dtypes.f32 [34, 127] ParamArg(slot=1, dtype=dtypes.f32)
129 Ops.SHRINK dtypes.f32 [128, 40, 10]
130 Ops.LOAD dtypes.f32 [129]
131 Ops.INDEX dtypes.f32 [130, 27]
132 Ops.INDEX dtypes.f32 [130, 7]
133 Ops.INDEX dtypes.f32 [130, 21]
134 Ops.INDEX dtypes.f32 [130, 15]
135 Ops.MUL dtypes.f32 [134, 45]
136 Ops.MULACC dtypes.f32 [133, 45, 135]
137 Ops.MULACC dtypes.f32 [132, 45, 136]
138 Ops.MULACC dtypes.f32 [131, 45, 137]
139 Ops.ADD dtypes.f32 [33, 138]
140 Ops.STORE dtypes.void [32, 139]
141 Ops.SHRINK dtypes.f32 [128, 58, 10]
142 Ops.LOAD dtypes.f32 [141]
143 Ops.INDEX dtypes.f32 [142, 27]
144 Ops.INDEX dtypes.f32 [142, 7]
145 Ops.INDEX dtypes.f32 [142, 21]
146 Ops.INDEX dtypes.f32 [142, 15]
147 Ops.MUL dtypes.f32 [146, 45]
148 Ops.MULACC dtypes.f32 [145, 45, 147]
149 Ops.MULACC dtypes.f32 [144, 45, 148]
150 Ops.MULACC dtypes.f32 [143, 45, 149]
151 Ops.ADD dtypes.f32 [56, 150]
152 Ops.STORE dtypes.void [55, 151]
153 Ops.SHRINK dtypes.f32 [128, 75, 10]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.INDEX dtypes.f32 [154, 27]
156 Ops.INDEX dtypes.f32 [154, 7]
157 Ops.INDEX dtypes.f32 [154, 21]
158 Ops.INDEX dtypes.f32 [154, 15]
159 Ops.MUL dtypes.f32 [158, 45]
160 Ops.MULACC dtypes.f32 [157, 45, 159]
161 Ops.MULACC dtypes.f32 [156, 45, 160]
162 Ops.MULACC dtypes.f32 [155, 45, 161]
163 Ops.ADD dtypes.f32 [72, 162]
164 Ops.STORE dtypes.void [71, 163]
165 Ops.SHRINK dtypes.f32 [128, 92, 10]
166 Ops.LOAD dtypes.f32 [165]
167 Ops.INDEX dtypes.f32 [166, 27]
168 Ops.INDEX dtypes.f32 [166, 7]
169 Ops.INDEX dtypes.f32 [166, 21]
170 Ops.INDEX dtypes.f32 [166, 15]
171 Ops.MUL dtypes.f32 [170, 45]
172 Ops.MULACC dtypes.f32 [169, 45, 171]
173 Ops.MULACC dtypes.f32 [168, 45, 172]
174 Ops.MULACC dtypes.f32 [167, 45, 173]
175 Ops.ADD dtypes.f32 [89, 174]
176 Ops.STORE dtypes.void [88, 175]
177 Ops.AFTER dtypes.void [0, 140, 152, 164, 176]
178 Ops.END dtypes.void [177, 30]
179 Ops.AFTER dtypes.f32 [12, 178]
180 Ops.INDEX dtypes.f32 [179, 15]
181 Ops.LOAD dtypes.f32 [180]
182 Ops.INDEX dtypes.f32 [179, 21]
183 Ops.LOAD dtypes.f32 [182]
184 Ops.INDEX dtypes.f32 [179, 7]
185 Ops.LOAD dtypes.f32 [184]
186 Ops.INDEX dtypes.f32 [179, 27]
187 Ops.LOAD dtypes.f32 [186]
188 Ops.STACK dtypes.f32 [181, 183, 185, 187]
189 Ops.STORE dtypes.void [125, 188]
190 Ops.AFTER dtypes.void [0, 189]
191 Ops.SINK dtypes.void [190] KernelInfo(name="r_16_4_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=8192, lds=16640, mem=16640), optimized=True)
192 Ops.LINEAR dtypes.void [3, 120, 9, 12, 121, 20, 21, 126, 127, 0, 1, 14, 15, 4, 5, 6, 7, 10, 13, 16, 17, 18, 22, 24, 26, 27, 28, 34, 128, 36, 37, 38, 44, 45, 57, 73, 74, 90, 91, 19, 23, 25, 29, 30, 31, 32, 33, 39, 40, 129, 130, 55, 56, 58, 141, 142, 71, 72, 75, 153, 154, 88, 89, 92, 165, 166, 131, 132, 133, 134, 135, 136, 137, 138, 139, 143, 144, 145, 146, 147, 148, 149, 150, 151, 155, 156, 157, 158, 159, 160, 161, 162, 163, 167, 168, 169, 170, 171, 172, 173, 174, 175, 140, 152, 164, 176, 177, 178, 122, 123, 179, 180, 181, 182, 183, 184, 185, 186, 187, 124, 8, 125, 188, 189, 190, 191]
193 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_16_4_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[4];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 16 */\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    int alu4 = ((gidx0<<8)+(Lidx0<<2));\n    float4 val1 = (*((device float4*)((((device float*)(val0))+alu4))));\n    float4 val2 = (*((device float4*)((((device float*)(val0))+(alu4+64)))));\n    float4 val3 = (*((device float4*)((((device float*)(val0))+(alu4+128)))));\n    float4 val4 = (*((device float4*)((((device float*)(val0))+(alu4+192)))));\n    *(buf0+0) = ((*(buf0+0))+fma(val1.w,2.0f,fma(val1.z,2.0f,fma(val1.y,2.0f,(val1.x*2.0f)))));\n    *(buf0+1) = ((*(buf0+1))+fma(val2.w,2.0f,fma(val2.z,2.0f,fma(val2.y,2.0f,(val2.x*2.0f)))));\n    *(buf0+2) = ((*(buf0+2))+fma(val3.w,2.0f,fma(val3.z,2.0f,fma(val3.y,2.0f,(val3.x*2.0f)))));\n    *(buf0+3) = ((*(buf0+3))+fma(val4.w,2.0f,fma(val4.z,2.0f,fma(val4.y,2.0f,(val4.x*2.0f)))));\n  }\n  unsigned long val5 = (*(((device unsigned long*)(args_16))+0));\n  *((device float4*)((((device float*)(val5))+(gidx0<<2)))) = float4((*(buf0+0)),(*(buf0+1)),(*(buf0+2)),(*(buf0+3)));\n}"
194 Ops.PROGRAM dtypes.void [191, 192, 193] ProgramInfo(global_size=(16, 1, 1), params=(%2, %35), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
195 Ops.SINK dtypes.void [119, 194]

