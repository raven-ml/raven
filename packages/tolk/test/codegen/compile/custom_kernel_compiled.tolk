# tolk D141 D151 golden=a43c5606a3b22c72f7a82610a552f9aa
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.u8 [0] ParamArg(slot=0, dtype=dtypes.u8, name="args")
2 Ops.BITCAST dtypes.u64 [1] dtypes.u64
3 Ops.CONST dtypes.weakint [] 0
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.INDEX dtypes.u64 [2, 4]
6 Ops.LOAD dtypes.u64 [5]
7 Ops.REFPARAM dtypes.f32 [0, 6] ParamArg(slot=0, dtype=dtypes.f32)
8 Ops.CONST dtypes.weakint [] 4
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHRINK dtypes.f32 [7, 4, 9]
11 Ops.CONST dtypes.weakint [] 1
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.u64 [2, 12]
14 Ops.LOAD dtypes.u64 [13]
15 Ops.REFPARAM dtypes.f32 [0, 14] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.SHRINK dtypes.f32 [15, 4, 9]
17 Ops.LOAD dtypes.f32 [16]
18 Ops.INDEX dtypes.f32 [17, 4]
19 Ops.INDEX dtypes.f32 [17, 12]
20 Ops.CONST dtypes.weakint [] 2
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f32 [17, 21]
23 Ops.CONST dtypes.weakint [] 3
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.f32 [17, 24]
26 Ops.SHRINK dtypes.f32 [15, 9, 9]
27 Ops.LOAD dtypes.f32 [26]
28 Ops.INDEX dtypes.f32 [27, 4]
29 Ops.INDEX dtypes.f32 [27, 12]
30 Ops.INDEX dtypes.f32 [27, 21]
31 Ops.INDEX dtypes.f32 [27, 24]
32 Ops.CONST dtypes.weakint [] 8
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.SHRINK dtypes.f32 [15, 33, 9]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.INDEX dtypes.f32 [35, 4]
37 Ops.INDEX dtypes.f32 [35, 12]
38 Ops.INDEX dtypes.f32 [35, 21]
39 Ops.INDEX dtypes.f32 [35, 24]
40 Ops.CONST dtypes.weakint [] 12
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.SHRINK dtypes.f32 [15, 41, 9]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.INDEX dtypes.f32 [43, 4]
45 Ops.INDEX dtypes.f32 [43, 12]
46 Ops.INDEX dtypes.f32 [43, 21]
47 Ops.INDEX dtypes.f32 [43, 24]
48 Ops.STACK dtypes.f32 [18, 19, 22, 25, 28, 29, 30, 31, 36, 37, 38, 39, 44, 45, 46, 47]
49 Ops.CONST dtypes.weakfloat [] 2.0
50 Ops.CAST dtypes.f32 [49] dtypes.f32
51 Ops.MUL dtypes.f32 [48, 50]
52 Ops.INDEX dtypes.f32 [51, 4]
53 Ops.INDEX dtypes.f32 [51, 12]
54 Ops.INDEX dtypes.f32 [51, 21]
55 Ops.INDEX dtypes.f32 [51, 24]
56 Ops.STACK dtypes.f32 [52, 53, 54, 55]
57 Ops.STORE dtypes.void [10, 56]
58 Ops.SHRINK dtypes.f32 [7, 9, 9]
59 Ops.INDEX dtypes.f32 [51, 9]
60 Ops.CONST dtypes.weakint [] 5
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.INDEX dtypes.f32 [51, 61]
63 Ops.CONST dtypes.weakint [] 6
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.INDEX dtypes.f32 [51, 64]
66 Ops.CONST dtypes.weakint [] 7
67 Ops.CAST dtypes.i32 [66] dtypes.i32
68 Ops.INDEX dtypes.f32 [51, 67]
69 Ops.STACK dtypes.f32 [59, 62, 65, 68]
70 Ops.STORE dtypes.void [58, 69]
71 Ops.SHRINK dtypes.f32 [7, 33, 9]
72 Ops.INDEX dtypes.f32 [51, 33]
73 Ops.CONST dtypes.weakint [] 9
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.INDEX dtypes.f32 [51, 74]
76 Ops.CONST dtypes.weakint [] 10
77 Ops.CAST dtypes.i32 [76] dtypes.i32
78 Ops.INDEX dtypes.f32 [51, 77]
79 Ops.CONST dtypes.weakint [] 11
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.INDEX dtypes.f32 [51, 80]
82 Ops.STACK dtypes.f32 [72, 75, 78, 81]
83 Ops.STORE dtypes.void [71, 82]
84 Ops.SHRINK dtypes.f32 [7, 41, 9]
85 Ops.INDEX dtypes.f32 [51, 41]
86 Ops.CONST dtypes.weakint [] 13
87 Ops.CAST dtypes.i32 [86] dtypes.i32
88 Ops.INDEX dtypes.f32 [51, 87]
89 Ops.CONST dtypes.weakint [] 14
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.INDEX dtypes.f32 [51, 90]
92 Ops.CONST dtypes.weakint [] 15
93 Ops.CAST dtypes.i32 [92] dtypes.i32
94 Ops.INDEX dtypes.f32 [51, 93]
95 Ops.STACK dtypes.f32 [85, 88, 91, 94]
96 Ops.STORE dtypes.void [84, 95]
97 Ops.SINK dtypes.void [57, 57, 57, 57, 70, 70, 70, 70, 83, 83, 83, 83, 96, 96, 96, 96] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=16, lds=128, mem=128), optimized=True)
98 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 8, 9, 15, 16, 17, 26, 27, 32, 33, 34, 35, 40, 41, 42, 43, 7, 10, 18, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30, 31, 36, 37, 38, 39, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 57, 70, 83, 96, 97]
99 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}*2.0f);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
100 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}*2.0f);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
101 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
102 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
103 Ops.PROGRAM dtypes.void [97, 98, 99, 100] ProgramInfo(params=(%101, %102), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
104 Ops.CONST dtypes.weakint [] 256
105 Ops.ALLOC dtypes.i8 [104] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
106 Ops.CONST dtypes.weakint [] 64
107 Ops.SHRINK dtypes.i8 [105, 3, 106]
108 Ops.BITCAST dtypes.f32 [107] dtypes.f32
109 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
110 Ops.CALL dtypes.void [103, 108, 109] CallInfo()
111 Ops.CAST dtypes.i32 [0] dtypes.i32
112 Ops.RANGE dtypes.i32 [111] (AxisType.LOOP, 0)
113 Ops.INDEX dtypes.f32 [7, 112]
114 Ops.INDEX dtypes.f32 [15, 112]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.CONST dtypes.weakfloat [] 1.0
117 Ops.CAST dtypes.f32 [116] dtypes.f32
118 Ops.ADD dtypes.f32 [115, 117]
119 Ops.STORE dtypes.void [113, 118]
120 Ops.END dtypes.void [119, 112]
121 Ops.SINK dtypes.void [120] KernelInfo(name="add_one_16", estimates=Estimates(ops=16, lds=128, mem=128), optimized=True)
122 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 7, 111, 15, 116, 117, 112, 114, 115, 113, 118, 119, 120, 121]
123 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void add_one_16(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    float val2 = (*(((float*)(val1))+Lidx0));\n    *(((float*)(val0))+Lidx0) = (val2+1.0f);\n  }\n}\n"
124 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void add_one_16(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    float val2 = (*(((float*)(val1))+Lidx0));\n    *(((float*)(val0))+Lidx0) = (val2+1.0f);\n  }\n}\n"
125 Ops.PROGRAM dtypes.void [121, 122, 123, 124] ProgramInfo(params=(%101, %102), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
126 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
127 Ops.CALL dtypes.void [125, 126, 108] CallInfo()
128 Ops.ADD dtypes.f32 [48, 117]
129 Ops.INDEX dtypes.f32 [128, 4]
130 Ops.INDEX dtypes.f32 [128, 12]
131 Ops.INDEX dtypes.f32 [128, 21]
132 Ops.INDEX dtypes.f32 [128, 24]
133 Ops.STACK dtypes.f32 [129, 130, 131, 132]
134 Ops.STORE dtypes.void [10, 133]
135 Ops.INDEX dtypes.f32 [128, 9]
136 Ops.INDEX dtypes.f32 [128, 61]
137 Ops.INDEX dtypes.f32 [128, 64]
138 Ops.INDEX dtypes.f32 [128, 67]
139 Ops.STACK dtypes.f32 [135, 136, 137, 138]
140 Ops.STORE dtypes.void [58, 139]
141 Ops.INDEX dtypes.f32 [128, 33]
142 Ops.INDEX dtypes.f32 [128, 74]
143 Ops.INDEX dtypes.f32 [128, 77]
144 Ops.INDEX dtypes.f32 [128, 80]
145 Ops.STACK dtypes.f32 [141, 142, 143, 144]
146 Ops.STORE dtypes.void [71, 145]
147 Ops.INDEX dtypes.f32 [128, 41]
148 Ops.INDEX dtypes.f32 [128, 87]
149 Ops.INDEX dtypes.f32 [128, 90]
150 Ops.INDEX dtypes.f32 [128, 93]
151 Ops.STACK dtypes.f32 [147, 148, 149, 150]
152 Ops.STORE dtypes.void [84, 151]
153 Ops.SINK dtypes.void [134, 134, 134, 134, 140, 140, 140, 140, 146, 146, 146, 146, 152, 152, 152, 152] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=16, lds=128, mem=128), optimized=True)
154 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 8, 9, 15, 16, 17, 26, 27, 32, 33, 34, 35, 40, 41, 42, 43, 7, 10, 18, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30, 31, 36, 37, 38, 39, 44, 45, 46, 47, 48, 116, 117, 128, 129, 130, 131, 132, 133, 58, 135, 60, 61, 136, 63, 64, 137, 66, 67, 138, 139, 71, 141, 73, 74, 142, 76, 77, 143, 79, 80, 144, 145, 84, 147, 86, 87, 148, 89, 90, 149, 92, 93, 150, 151, 134, 140, 146, 152, 153]
155 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}+1.0f);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
156 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}+1.0f);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
157 Ops.PROGRAM dtypes.void [153, 154, 155, 156] ProgramInfo(params=(%101, %102), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
158 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
159 Ops.CALL dtypes.void [157, 158, 126] CallInfo()
160 Ops.LINEAR dtypes.void [110, 127, 159]

