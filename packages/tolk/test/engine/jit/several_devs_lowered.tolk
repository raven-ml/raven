# tolk D141 D151 golden=7bf1d3170903ee649593b43737eea4b0
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
3 Ops.STORE dtypes.void [1, 2]
4 Ops.CONST dtypes.weakint [] 512
5 Ops.ALLOC dtypes.i8 [4] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU:1")
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CONST dtypes.weakint [] 64
8 Ops.SHRINK dtypes.i8 [5, 6, 7]
9 Ops.BITCAST dtypes.f32 [8] dtypes.f32
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
11 Ops.CALL dtypes.void [3, 9, 10] CallInfo()
12 Ops.CONST dtypes.weakint [] 256
13 Ops.SHRINK dtypes.i8 [5, 12, 7]
14 Ops.BITCAST dtypes.f32 [13] dtypes.f32
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
16 Ops.CALL dtypes.void [3, 14, 15] CallInfo()
17 Ops.CONST dtypes.weakint [] 24
18 Ops.PARAM dtypes.u8 [17] ParamArg(slot=0, dtype=dtypes.u8, name="args")
19 Ops.BITCAST dtypes.u64 [18] dtypes.u64
20 Ops.CAST dtypes.i32 [6] dtypes.i32
21 Ops.INDEX dtypes.u64 [19, 20]
22 Ops.LOAD dtypes.u64 [21]
23 Ops.REFPARAM dtypes.f32 [0, 22] ParamArg(slot=0, dtype=dtypes.f32)
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.SHRINK dtypes.f32 [23, 20, 25]
27 Ops.CONST dtypes.weakint [] 1
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.INDEX dtypes.u64 [19, 28]
30 Ops.LOAD dtypes.u64 [29]
31 Ops.REFPARAM dtypes.f32 [0, 30] ParamArg(slot=1, dtype=dtypes.f32)
32 Ops.SHRINK dtypes.f32 [31, 20, 25]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.INDEX dtypes.f32 [33, 20]
35 Ops.INDEX dtypes.f32 [33, 28]
36 Ops.CONST dtypes.weakint [] 2
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.INDEX dtypes.f32 [33, 37]
39 Ops.CONST dtypes.weakint [] 3
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.INDEX dtypes.f32 [33, 40]
42 Ops.SHRINK dtypes.f32 [31, 25, 25]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.INDEX dtypes.f32 [43, 20]
45 Ops.INDEX dtypes.f32 [43, 28]
46 Ops.INDEX dtypes.f32 [43, 37]
47 Ops.INDEX dtypes.f32 [43, 40]
48 Ops.CONST dtypes.weakint [] 8
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.SHRINK dtypes.f32 [31, 49, 25]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.INDEX dtypes.f32 [51, 20]
53 Ops.INDEX dtypes.f32 [51, 28]
54 Ops.INDEX dtypes.f32 [51, 37]
55 Ops.INDEX dtypes.f32 [51, 40]
56 Ops.CONST dtypes.weakint [] 12
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.SHRINK dtypes.f32 [31, 57, 25]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.INDEX dtypes.f32 [59, 20]
61 Ops.INDEX dtypes.f32 [59, 28]
62 Ops.INDEX dtypes.f32 [59, 37]
63 Ops.INDEX dtypes.f32 [59, 40]
64 Ops.STACK dtypes.f32 [34, 35, 38, 41, 44, 45, 46, 47, 52, 53, 54, 55, 60, 61, 62, 63]
65 Ops.INDEX dtypes.u64 [19, 37]
66 Ops.LOAD dtypes.u64 [65]
67 Ops.REFPARAM dtypes.f32 [0, 66] ParamArg(slot=2, dtype=dtypes.f32)
68 Ops.SHRINK dtypes.f32 [67, 20, 25]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.INDEX dtypes.f32 [69, 20]
71 Ops.INDEX dtypes.f32 [69, 28]
72 Ops.INDEX dtypes.f32 [69, 37]
73 Ops.INDEX dtypes.f32 [69, 40]
74 Ops.SHRINK dtypes.f32 [67, 25, 25]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.INDEX dtypes.f32 [75, 20]
77 Ops.INDEX dtypes.f32 [75, 28]
78 Ops.INDEX dtypes.f32 [75, 37]
79 Ops.INDEX dtypes.f32 [75, 40]
80 Ops.SHRINK dtypes.f32 [67, 49, 25]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.INDEX dtypes.f32 [81, 20]
83 Ops.INDEX dtypes.f32 [81, 28]
84 Ops.INDEX dtypes.f32 [81, 37]
85 Ops.INDEX dtypes.f32 [81, 40]
86 Ops.SHRINK dtypes.f32 [67, 57, 25]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.INDEX dtypes.f32 [87, 20]
89 Ops.INDEX dtypes.f32 [87, 28]
90 Ops.INDEX dtypes.f32 [87, 37]
91 Ops.INDEX dtypes.f32 [87, 40]
92 Ops.STACK dtypes.f32 [70, 71, 72, 73, 76, 77, 78, 79, 82, 83, 84, 85, 88, 89, 90, 91]
93 Ops.ADD dtypes.f32 [64, 92]
94 Ops.INDEX dtypes.f32 [93, 20]
95 Ops.INDEX dtypes.f32 [93, 28]
96 Ops.INDEX dtypes.f32 [93, 37]
97 Ops.INDEX dtypes.f32 [93, 40]
98 Ops.STACK dtypes.f32 [94, 95, 96, 97]
99 Ops.STORE dtypes.void [26, 98]
100 Ops.SHRINK dtypes.f32 [23, 25, 25]
101 Ops.INDEX dtypes.f32 [93, 25]
102 Ops.CONST dtypes.weakint [] 5
103 Ops.CAST dtypes.i32 [102] dtypes.i32
104 Ops.INDEX dtypes.f32 [93, 103]
105 Ops.CONST dtypes.weakint [] 6
106 Ops.CAST dtypes.i32 [105] dtypes.i32
107 Ops.INDEX dtypes.f32 [93, 106]
108 Ops.CONST dtypes.weakint [] 7
109 Ops.CAST dtypes.i32 [108] dtypes.i32
110 Ops.INDEX dtypes.f32 [93, 109]
111 Ops.STACK dtypes.f32 [101, 104, 107, 110]
112 Ops.STORE dtypes.void [100, 111]
113 Ops.SHRINK dtypes.f32 [23, 49, 25]
114 Ops.INDEX dtypes.f32 [93, 49]
115 Ops.CONST dtypes.weakint [] 9
116 Ops.CAST dtypes.i32 [115] dtypes.i32
117 Ops.INDEX dtypes.f32 [93, 116]
118 Ops.CONST dtypes.weakint [] 10
119 Ops.CAST dtypes.i32 [118] dtypes.i32
120 Ops.INDEX dtypes.f32 [93, 119]
121 Ops.CONST dtypes.weakint [] 11
122 Ops.CAST dtypes.i32 [121] dtypes.i32
123 Ops.INDEX dtypes.f32 [93, 122]
124 Ops.STACK dtypes.f32 [114, 117, 120, 123]
125 Ops.STORE dtypes.void [113, 124]
126 Ops.SHRINK dtypes.f32 [23, 57, 25]
127 Ops.INDEX dtypes.f32 [93, 57]
128 Ops.CONST dtypes.weakint [] 13
129 Ops.CAST dtypes.i32 [128] dtypes.i32
130 Ops.INDEX dtypes.f32 [93, 129]
131 Ops.CONST dtypes.weakint [] 14
132 Ops.CAST dtypes.i32 [131] dtypes.i32
133 Ops.INDEX dtypes.f32 [93, 132]
134 Ops.CONST dtypes.weakint [] 15
135 Ops.CAST dtypes.i32 [134] dtypes.i32
136 Ops.INDEX dtypes.f32 [93, 135]
137 Ops.STACK dtypes.f32 [127, 130, 133, 136]
138 Ops.STORE dtypes.void [126, 137]
139 Ops.SINK dtypes.void [99, 99, 99, 99, 112, 112, 112, 112, 125, 125, 125, 125, 138, 138, 138, 138] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=16, lds=192, mem=192), optimized=True)
140 Ops.LINEAR dtypes.void [17, 18, 19, 6, 20, 21, 22, 27, 28, 29, 30, 0, 24, 25, 31, 32, 33, 42, 43, 48, 49, 50, 51, 56, 57, 58, 59, 36, 37, 65, 66, 67, 68, 69, 74, 75, 80, 81, 86, 87, 23, 26, 34, 35, 38, 39, 40, 41, 44, 45, 46, 47, 52, 53, 54, 55, 60, 61, 62, 63, 64, 70, 71, 72, 73, 76, 77, 78, 79, 82, 83, 84, 85, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 99, 112, 125, 138, 139]
141 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_24))+2));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}+(float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]});\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
142 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_24))+2));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}+(float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]});\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
143 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
144 Ops.PROGRAM dtypes.void [139, 140, 141, 142] ProgramInfo(params=(%1, %2, %143), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
145 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU:1")
146 Ops.CALL dtypes.void [144, 145, 9, 14] CallInfo()
147 Ops.MUL dtypes.f32 [64, 92]
148 Ops.INDEX dtypes.f32 [147, 20]
149 Ops.INDEX dtypes.f32 [147, 28]
150 Ops.INDEX dtypes.f32 [147, 37]
151 Ops.INDEX dtypes.f32 [147, 40]
152 Ops.STACK dtypes.f32 [148, 149, 150, 151]
153 Ops.STORE dtypes.void [26, 152]
154 Ops.INDEX dtypes.f32 [147, 25]
155 Ops.INDEX dtypes.f32 [147, 103]
156 Ops.INDEX dtypes.f32 [147, 106]
157 Ops.INDEX dtypes.f32 [147, 109]
158 Ops.STACK dtypes.f32 [154, 155, 156, 157]
159 Ops.STORE dtypes.void [100, 158]
160 Ops.INDEX dtypes.f32 [147, 49]
161 Ops.INDEX dtypes.f32 [147, 116]
162 Ops.INDEX dtypes.f32 [147, 119]
163 Ops.INDEX dtypes.f32 [147, 122]
164 Ops.STACK dtypes.f32 [160, 161, 162, 163]
165 Ops.STORE dtypes.void [113, 164]
166 Ops.INDEX dtypes.f32 [147, 57]
167 Ops.INDEX dtypes.f32 [147, 129]
168 Ops.INDEX dtypes.f32 [147, 132]
169 Ops.INDEX dtypes.f32 [147, 135]
170 Ops.STACK dtypes.f32 [166, 167, 168, 169]
171 Ops.STORE dtypes.void [126, 170]
172 Ops.SINK dtypes.void [153, 153, 153, 153, 159, 159, 159, 159, 165, 165, 165, 165, 171, 171, 171, 171] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=16, lds=192, mem=192), optimized=True)
173 Ops.LINEAR dtypes.void [17, 18, 19, 6, 20, 21, 22, 27, 28, 29, 30, 0, 24, 25, 31, 32, 33, 42, 43, 48, 49, 50, 51, 56, 57, 58, 59, 36, 37, 65, 66, 67, 68, 69, 74, 75, 80, 81, 86, 87, 23, 26, 34, 35, 38, 39, 40, 41, 44, 45, 46, 47, 52, 53, 54, 55, 60, 61, 62, 63, 64, 70, 71, 72, 73, 76, 77, 78, 79, 82, 83, 84, 85, 88, 89, 90, 91, 92, 147, 148, 149, 150, 151, 152, 100, 154, 102, 103, 155, 105, 106, 156, 108, 109, 157, 158, 113, 160, 115, 116, 161, 118, 119, 162, 121, 122, 163, 164, 126, 166, 128, 129, 167, 131, 132, 168, 134, 135, 169, 170, 153, 159, 165, 171, 172]
174 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_24))+2));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}*(float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]});\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
175 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_24))+2));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}*(float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]});\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
176 Ops.PROGRAM dtypes.void [172, 173, 174, 175] ProgramInfo(params=(%1, %2, %143), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
177 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU:1")
178 Ops.CALL dtypes.void [176, 177, 9, 14] CallInfo()
179 Ops.LINEAR dtypes.void [11, 16, 146, 178]

