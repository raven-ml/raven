# tolk D80 D141 D151 golden=59102043d351ba767d13af2398f11e32
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 1024
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 8), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 8), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 7
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 8
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.AFTER dtypes.i32 [12, 6]
14 Ops.RANGE dtypes.i32 [13] (AxisType.WEAK, 1)
15 Ops.CONST dtypes.weakint [] 4
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.SHL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [10, 17]
19 Ops.SHRINK dtypes.f32 [2, 18, 16]
20 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
21 Ops.SHRINK dtypes.f32 [20, 18, 16]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.CONST dtypes.weakint [] 0
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.f32 [22, 24]
26 Ops.CONST dtypes.weakint [] 1
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.INDEX dtypes.f32 [22, 27]
29 Ops.CONST dtypes.weakint [] 2
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.INDEX dtypes.f32 [22, 30]
32 Ops.CONST dtypes.weakint [] 3
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.INDEX dtypes.f32 [22, 33]
35 Ops.ADD dtypes.i32 [18, 16]
36 Ops.SHRINK dtypes.f32 [20, 35, 16]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.INDEX dtypes.f32 [37, 24]
39 Ops.INDEX dtypes.f32 [37, 27]
40 Ops.INDEX dtypes.f32 [37, 30]
41 Ops.INDEX dtypes.f32 [37, 33]
42 Ops.ADD dtypes.i32 [18, 12]
43 Ops.SHRINK dtypes.f32 [20, 42, 16]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.INDEX dtypes.f32 [44, 24]
46 Ops.INDEX dtypes.f32 [44, 27]
47 Ops.INDEX dtypes.f32 [44, 30]
48 Ops.INDEX dtypes.f32 [44, 33]
49 Ops.CONST dtypes.weakint [] 12
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.ADD dtypes.i32 [18, 50]
52 Ops.SHRINK dtypes.f32 [20, 51, 16]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.INDEX dtypes.f32 [53, 24]
55 Ops.INDEX dtypes.f32 [53, 27]
56 Ops.INDEX dtypes.f32 [53, 30]
57 Ops.INDEX dtypes.f32 [53, 33]
58 Ops.STACK dtypes.f32 [25, 28, 31, 34, 38, 39, 40, 41, 45, 46, 47, 48, 54, 55, 56, 57]
59 Ops.PARAM dtypes.f32 [11] ParamArg(slot=2, dtype=dtypes.f32)
60 Ops.INDEX dtypes.f32 [59, 7]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.STACK dtypes.f32 [61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61]
63 Ops.ADD dtypes.f32 [58, 62]
64 Ops.PARAM dtypes.f32 [11] ParamArg(slot=3, dtype=dtypes.f32)
65 Ops.INDEX dtypes.f32 [64, 7]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.STACK dtypes.f32 [66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66]
68 Ops.MUL dtypes.f32 [63, 67]
69 Ops.INDEX dtypes.f32 [68, 24]
70 Ops.INDEX dtypes.f32 [68, 27]
71 Ops.INDEX dtypes.f32 [68, 30]
72 Ops.INDEX dtypes.f32 [68, 33]
73 Ops.STACK dtypes.f32 [69, 70, 71, 72]
74 Ops.STORE dtypes.void [19, 73]
75 Ops.SHRINK dtypes.f32 [2, 35, 16]
76 Ops.INDEX dtypes.f32 [68, 16]
77 Ops.CONST dtypes.weakint [] 5
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.INDEX dtypes.f32 [68, 78]
80 Ops.CONST dtypes.weakint [] 6
81 Ops.CAST dtypes.i32 [80] dtypes.i32
82 Ops.INDEX dtypes.f32 [68, 81]
83 Ops.INDEX dtypes.f32 [68, 9]
84 Ops.STACK dtypes.f32 [76, 79, 82, 83]
85 Ops.STORE dtypes.void [75, 84]
86 Ops.SHRINK dtypes.f32 [2, 42, 16]
87 Ops.INDEX dtypes.f32 [68, 12]
88 Ops.CONST dtypes.weakint [] 9
89 Ops.CAST dtypes.i32 [88] dtypes.i32
90 Ops.INDEX dtypes.f32 [68, 89]
91 Ops.CONST dtypes.weakint [] 10
92 Ops.CAST dtypes.i32 [91] dtypes.i32
93 Ops.INDEX dtypes.f32 [68, 92]
94 Ops.CONST dtypes.weakint [] 11
95 Ops.CAST dtypes.i32 [94] dtypes.i32
96 Ops.INDEX dtypes.f32 [68, 95]
97 Ops.STACK dtypes.f32 [87, 90, 93, 96]
98 Ops.STORE dtypes.void [86, 97]
99 Ops.SHRINK dtypes.f32 [2, 51, 16]
100 Ops.INDEX dtypes.f32 [68, 50]
101 Ops.CONST dtypes.weakint [] 13
102 Ops.CAST dtypes.i32 [101] dtypes.i32
103 Ops.INDEX dtypes.f32 [68, 102]
104 Ops.CONST dtypes.weakint [] 14
105 Ops.CAST dtypes.i32 [104] dtypes.i32
106 Ops.INDEX dtypes.f32 [68, 105]
107 Ops.CONST dtypes.weakint [] 15
108 Ops.CAST dtypes.i32 [107] dtypes.i32
109 Ops.INDEX dtypes.f32 [68, 108]
110 Ops.STACK dtypes.f32 [100, 103, 106, 109]
111 Ops.STORE dtypes.void [99, 110]
112 Ops.AFTER dtypes.void [0, 74, 85, 98, 111]
113 Ops.END dtypes.void [112, 14]
114 Ops.END dtypes.void [113, 6]
115 Ops.SINK dtypes.void [114] KernelInfo(name="E_8_8_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.UPCAST)),), optimized=True, split=(8, 4, 5))
116 Ops.CONST dtypes.weakint [] 48
117 Ops.PARAM dtypes.u8 [116] ParamArg(slot=0, dtype=dtypes.u8, name="args")
118 Ops.BITCAST dtypes.u64 [117] dtypes.u64
119 Ops.INDEX dtypes.u64 [118, 24]
120 Ops.LOAD dtypes.u64 [119]
121 Ops.REFPARAM dtypes.f32 [1, 120] ParamArg(slot=0, dtype=dtypes.f32)
122 Ops.BITCAST dtypes.i32 [117] dtypes.i32
123 Ops.INDEX dtypes.i32 [122, 12]
124 Ops.LOAD dtypes.i32 [123]
125 Ops.INDEX dtypes.i32 [122, 89]
126 Ops.LOAD dtypes.i32 [125]
127 Ops.SUB dtypes.i32 [126, 124]
128 Ops.RANGE dtypes.i32 [127] (AxisType.WEAK, 0)
129 Ops.ADD dtypes.i32 [124, 128]
130 Ops.SHL dtypes.i32 [129, 9]
131 Ops.AFTER dtypes.i32 [12, 128]
132 Ops.RANGE dtypes.i32 [131] (AxisType.WEAK, 1)
133 Ops.SHL dtypes.i32 [132, 16]
134 Ops.ADD dtypes.i32 [130, 133]
135 Ops.SHRINK dtypes.f32 [121, 134, 16]
136 Ops.INDEX dtypes.u64 [118, 27]
137 Ops.LOAD dtypes.u64 [136]
138 Ops.REFPARAM dtypes.f32 [1, 137] ParamArg(slot=1, dtype=dtypes.f32)
139 Ops.SHRINK dtypes.f32 [138, 134, 16]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.INDEX dtypes.f32 [140, 24]
142 Ops.INDEX dtypes.f32 [140, 27]
143 Ops.INDEX dtypes.f32 [140, 30]
144 Ops.INDEX dtypes.f32 [140, 33]
145 Ops.ADD dtypes.i32 [134, 16]
146 Ops.SHRINK dtypes.f32 [138, 145, 16]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.INDEX dtypes.f32 [147, 24]
149 Ops.INDEX dtypes.f32 [147, 27]
150 Ops.INDEX dtypes.f32 [147, 30]
151 Ops.INDEX dtypes.f32 [147, 33]
152 Ops.ADD dtypes.i32 [134, 12]
153 Ops.SHRINK dtypes.f32 [138, 152, 16]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.INDEX dtypes.f32 [154, 24]
156 Ops.INDEX dtypes.f32 [154, 27]
157 Ops.INDEX dtypes.f32 [154, 30]
158 Ops.INDEX dtypes.f32 [154, 33]
159 Ops.ADD dtypes.i32 [134, 50]
160 Ops.SHRINK dtypes.f32 [138, 159, 16]
161 Ops.LOAD dtypes.f32 [160]
162 Ops.INDEX dtypes.f32 [161, 24]
163 Ops.INDEX dtypes.f32 [161, 27]
164 Ops.INDEX dtypes.f32 [161, 30]
165 Ops.INDEX dtypes.f32 [161, 33]
166 Ops.STACK dtypes.f32 [141, 142, 143, 144, 148, 149, 150, 151, 155, 156, 157, 158, 162, 163, 164, 165]
167 Ops.INDEX dtypes.u64 [118, 30]
168 Ops.LOAD dtypes.u64 [167]
169 Ops.REFPARAM dtypes.f32 [11, 168] ParamArg(slot=2, dtype=dtypes.f32)
170 Ops.INDEX dtypes.f32 [169, 129]
171 Ops.LOAD dtypes.f32 [170]
172 Ops.STACK dtypes.f32 [171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171]
173 Ops.ADD dtypes.f32 [166, 172]
174 Ops.INDEX dtypes.u64 [118, 33]
175 Ops.LOAD dtypes.u64 [174]
176 Ops.REFPARAM dtypes.f32 [11, 175] ParamArg(slot=3, dtype=dtypes.f32)
177 Ops.INDEX dtypes.f32 [176, 129]
178 Ops.LOAD dtypes.f32 [177]
179 Ops.STACK dtypes.f32 [178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178]
180 Ops.MUL dtypes.f32 [173, 179]
181 Ops.INDEX dtypes.f32 [180, 24]
182 Ops.INDEX dtypes.f32 [180, 27]
183 Ops.INDEX dtypes.f32 [180, 30]
184 Ops.INDEX dtypes.f32 [180, 33]
185 Ops.STACK dtypes.f32 [181, 182, 183, 184]
186 Ops.STORE dtypes.void [135, 185]
187 Ops.SHRINK dtypes.f32 [121, 145, 16]
188 Ops.INDEX dtypes.f32 [180, 16]
189 Ops.INDEX dtypes.f32 [180, 78]
190 Ops.INDEX dtypes.f32 [180, 81]
191 Ops.INDEX dtypes.f32 [180, 9]
192 Ops.STACK dtypes.f32 [188, 189, 190, 191]
193 Ops.STORE dtypes.void [187, 192]
194 Ops.SHRINK dtypes.f32 [121, 152, 16]
195 Ops.INDEX dtypes.f32 [180, 12]
196 Ops.INDEX dtypes.f32 [180, 89]
197 Ops.INDEX dtypes.f32 [180, 92]
198 Ops.INDEX dtypes.f32 [180, 95]
199 Ops.STACK dtypes.f32 [195, 196, 197, 198]
200 Ops.STORE dtypes.void [194, 199]
201 Ops.SHRINK dtypes.f32 [121, 159, 16]
202 Ops.INDEX dtypes.f32 [180, 50]
203 Ops.INDEX dtypes.f32 [180, 102]
204 Ops.INDEX dtypes.f32 [180, 105]
205 Ops.INDEX dtypes.f32 [180, 108]
206 Ops.STACK dtypes.f32 [202, 203, 204, 205]
207 Ops.STORE dtypes.void [201, 206]
208 Ops.AFTER dtypes.void [0, 186, 193, 200, 207]
209 Ops.END dtypes.void [208, 132]
210 Ops.END dtypes.void [209, 128]
211 Ops.SINK dtypes.void [210] KernelInfo(name="E_8_8_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=2048, lds=8256, mem=8256), optimized=True, split=(8, 4, 5))
212 Ops.LINEAR dtypes.void [116, 117, 118, 23, 24, 119, 120, 122, 11, 12, 123, 124, 88, 89, 125, 126, 26, 27, 136, 137, 29, 30, 167, 168, 32, 33, 174, 175, 0, 1, 121, 127, 8, 9, 15, 16, 138, 49, 50, 169, 176, 77, 78, 80, 81, 91, 92, 94, 95, 101, 102, 104, 105, 107, 108, 128, 129, 170, 171, 177, 178, 130, 131, 172, 179, 132, 133, 134, 139, 140, 145, 146, 147, 152, 153, 154, 159, 160, 161, 135, 141, 142, 143, 144, 148, 149, 150, 151, 155, 156, 157, 158, 162, 163, 164, 165, 166, 173, 180, 181, 182, 183, 184, 185, 187, 188, 189, 190, 191, 192, 194, 195, 196, 197, 198, 199, 201, 202, 203, 204, 205, 206, 186, 193, 200, 207, 208, 209, 210, 211]
213 Ops.SOURCE dtypes.void [] "typedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_8_8_16(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val6 = (*(((float*)(val4))+alu0));\n    float val7 = (*(((float*)(val5))+alu0));\n    for (int Lidx1 = 0; Lidx1 < 8; Lidx1++) {\n      int alu1 = ((alu0<<7)+(Lidx1<<4));\n      float4 val8 = (*((float4*)((((float*)(val3))+alu1))));\n      int alu2 = (alu1+4);\n      float4 val9 = (*((float4*)((((float*)(val3))+alu2))));\n      int alu3 = (alu1+8);\n      float4 val10 = (*((float4*)((((float*)(val3))+alu3))));\n      int alu4 = (alu1+12);\n      float4 val11 = (*((float4*)((((float*)(val3))+alu4))));\n      float16 alu5 = (((float16){val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3],val11[0],val11[1],val11[2],val11[3]}+(float16){val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6,val6})*(float16){val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7,val7});\n      *((float4*)((((float*)(val0))+alu1))) = ((float4)__builtin_shufflevector(alu5, alu5, 0, 1, 2, 3));\n      *((float4*)((((float*)(val0))+alu2))) = ((float4)__builtin_shufflevector(alu5, alu5, 4, 5, 6, 7));\n      *((float4*)((((float*)(val0))+alu3))) = ((float4)__builtin_shufflevector(alu5, alu5, 8, 9, 10, 11));\n      *((float4*)((((float*)(val0))+alu4))) = ((float4)__builtin_shufflevector(alu5, alu5, 12, 13, 14, 15));\n    }\n  }\n}\n"
214 Ops.PROGRAM dtypes.void [211, 212, 213] ProgramInfo(global_size=(8, 1, 1), params=(%2, %20, %59, %64, %3, %4), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
215 Ops.SINK dtypes.void [115, 214]

