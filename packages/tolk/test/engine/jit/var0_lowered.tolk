# tolk D25 D141 D151 D515 golden=517bed0be8d278b20d5eeacf8135b1bf
0 Ops.CONST dtypes.weakint [] 3
1 Ops.CONST dtypes.weakint [] 24
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] 2
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHRINK dtypes.f32 [8, 5, 10]
12 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.STACK dtypes.void []
14 Ops.CAST dtypes.i32 [0] dtypes.i32
15 Ops.SHRINK dtypes.f32 [12, 5, 14]
16 Ops.CONST dtypes.weakfloat [] 0.0
17 Ops.CAST dtypes.f32 [16] dtypes.f32
18 Ops.STACK dtypes.f32 [17, 17, 17]
19 Ops.STORE dtypes.void [15, 18]
20 Ops.BITCAST dtypes.i32 [2] dtypes.i32
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.i32 [20, 22]
24 Ops.LOAD dtypes.i32 [23]
25 Ops.RANGE dtypes.i32 [24] (AxisType.WEAK, 0)
26 Ops.AFTER dtypes.f32 [12, 19, 25]
27 Ops.SHRINK dtypes.f32 [26, 5, 14]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CONST dtypes.weakint [] 30
30 Ops.CONST dtypes.weakint [] 1
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.INDEX dtypes.u64 [3, 31]
33 Ops.LOAD dtypes.u64 [32]
34 Ops.REFPARAM dtypes.f32 [29, 33] ParamArg(slot=1, dtype=dtypes.f32)
35 Ops.MUL dtypes.i32 [25, 14]
36 Ops.INDEX dtypes.f32 [34, 35]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.ADD dtypes.i32 [35, 31]
39 Ops.INDEX dtypes.f32 [34, 38]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.ADD dtypes.i32 [35, 10]
42 Ops.INDEX dtypes.f32 [34, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.STACK dtypes.f32 [37, 40, 43]
45 Ops.ADD dtypes.f32 [28, 44]
46 Ops.STORE dtypes.void [27, 45]
47 Ops.AFTER dtypes.void [13, 46]
48 Ops.END dtypes.void [47, 25]
49 Ops.AFTER dtypes.f32 [12, 48]
50 Ops.SHRINK dtypes.f32 [49, 5, 14]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.CONST dtypes.weakfloat [] 1.0
53 Ops.CAST dtypes.f32 [52] dtypes.f32
54 Ops.CAST dtypes.f32 [24] dtypes.f32
55 Ops.FDIV dtypes.f32 [53, 54]
56 Ops.MUL dtypes.f32 [51, 55]
57 Ops.INDEX dtypes.f32 [56, 5]
58 Ops.INDEX dtypes.f32 [56, 31]
59 Ops.STACK dtypes.f32 [57, 58]
60 Ops.STORE dtypes.void [11, 59]
61 Ops.INDEX dtypes.f32 [8, 10]
62 Ops.INDEX dtypes.f32 [56, 10]
63 Ops.STORE dtypes.void [61, 62]
64 Ops.PARAM dtypes.i32 [13] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
65 Ops.MUL dtypes.i32 [64, 0]
66 Ops.ADD dtypes.i32 [65, 21]
67 Ops.MUL dtypes.i32 [30, 64]
68 Ops.MUL dtypes.i32 [21, 67]
69 Ops.ADD dtypes.i32 [4, 68]
70 Ops.ADD dtypes.i32 [69, 68]
71 Ops.ADD dtypes.i32 [70, 68]
72 Ops.ADD dtypes.i32 [71, 21]
73 Ops.CONST dtypes.weakint [] 8
74 Ops.ADD dtypes.i32 [72, 73]
75 Ops.CONST dtypes.weakint [] 12
76 Ops.MUL dtypes.i32 [64, 75]
77 Ops.ADD dtypes.i32 [4, 76]
78 Ops.ADD dtypes.i32 [77, 75]
79 Ops.SINK dtypes.void [60, 60, 63] KernelInfo(name="r_3_i", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)),), estimates=Estimates(ops=%66, lds=%74, mem=%78), optimized=True)
80 Ops.LINEAR dtypes.void [1, 2, 0, 12, 21, 22, 20, 23, 24, 30, 31, 3, 32, 33, 29, 34, 13, 16, 17, 18, 4, 5, 14, 15, 9, 10, 19, 25, 35, 38, 39, 40, 41, 42, 43, 36, 37, 26, 27, 28, 44, 45, 46, 47, 48, 6, 7, 49, 50, 51, 8, 54, 52, 53, 55, 56, 57, 58, 59, 61, 62, 11, 63, 60, 79]
81 Ops.SOURCE dtypes.void [] "typedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\ntypedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void r_3_i(unsigned char* restrict args_24) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_24))+4));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    int alu1 = (Lidx0*3);\n    float val2 = (*(((float*)(val1))+(alu1+1)));\n    float val3 = (*(((float*)(val1))+(alu1+2)));\n    float val4 = (*(((float*)(val1))+alu1));\n    *((float3*)((buf0+0))) = ((*((float3*)((buf0+0))))+(float3){val4,val2,val3});\n  }\n  unsigned long val5 = (*(((unsigned long*)(args_24))+0));\n  float3 alu4 = ((*((float3*)((buf0+0))))*(1.0f/((float)(val0))));\n  *(((float*)(val5))+2) = alu4[2];\n  *((float2*)((((float*)(val5))+0))) = ((float2)__builtin_shufflevector(alu4, alu4, 0, 1));\n}\n"
82 Ops.BINARY dtypes.u8 [] b"typedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\ntypedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void r_3_i(unsigned char* restrict args_24) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_24))+4));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    int alu1 = (Lidx0*3);\n    float val2 = (*(((float*)(val1))+(alu1+1)));\n    float val3 = (*(((float*)(val1))+(alu1+2)));\n    float val4 = (*(((float*)(val1))+alu1));\n    *((float3*)((buf0+0))) = ((*((float3*)((buf0+0))))+(float3){val4,val2,val3});\n  }\n  unsigned long val5 = (*(((unsigned long*)(args_24))+0));\n  float3 alu4 = ((*((float3*)((buf0+0))))*(1.0f/((float)(val0))));\n  *(((float*)(val5))+2) = alu4[2];\n  *((float2*)((((float*)(val5))+0))) = ((float2)__builtin_shufflevector(alu4, alu4, 0, 1));\n}\n"
83 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
84 Ops.PARAM dtypes.f32 [29] ParamArg(slot=1, dtype=dtypes.f32)
85 Ops.PROGRAM dtypes.void [79, 80, 81, 82] ProgramInfo(params=(%83, %84, %64), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
86 Ops.CONST dtypes.weakint [] 256
87 Ops.ALLOC dtypes.i8 [86] ParamArg(slot=5, dtype=dtypes.i8, device="CPU")
88 Ops.SHRINK dtypes.i8 [87, 4, 75]
89 Ops.BITCAST dtypes.f32 [88] dtypes.f32
90 Ops.PARAM dtypes.f32 [29] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
91 Ops.CALL dtypes.void [85, 89, 90] CallInfo()
92 Ops.CONST dtypes.weakint [] 32
93 Ops.PARAM dtypes.u8 [92] ParamArg(slot=0, dtype=dtypes.u8, name="args")
94 Ops.BITCAST dtypes.u64 [93] dtypes.u64
95 Ops.INDEX dtypes.u64 [94, 5]
96 Ops.LOAD dtypes.u64 [95]
97 Ops.REFPARAM dtypes.f32 [0, 96] ParamArg(slot=0, dtype=dtypes.f32)
98 Ops.SHRINK dtypes.f32 [97, 5, 10]
99 Ops.BITCAST dtypes.i32 [93] dtypes.i32
100 Ops.CONST dtypes.weakint [] 6
101 Ops.CAST dtypes.i32 [100] dtypes.i32
102 Ops.INDEX dtypes.i32 [99, 101]
103 Ops.LOAD dtypes.i32 [102]
104 Ops.RANGE dtypes.i32 [103] (AxisType.WEAK, 0)
105 Ops.AFTER dtypes.f32 [12, 19, 104]
106 Ops.SHRINK dtypes.f32 [105, 5, 14]
107 Ops.INDEX dtypes.u64 [94, 31]
108 Ops.LOAD dtypes.u64 [107]
109 Ops.REFPARAM dtypes.f32 [29, 108] ParamArg(slot=1, dtype=dtypes.f32)
110 Ops.MUL dtypes.i32 [104, 14]
111 Ops.INDEX dtypes.f32 [109, 110]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.ADD dtypes.i32 [110, 31]
114 Ops.INDEX dtypes.f32 [109, 113]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.ADD dtypes.i32 [110, 10]
117 Ops.INDEX dtypes.f32 [109, 116]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.STACK dtypes.f32 [112, 115, 118]
120 Ops.INDEX dtypes.u64 [94, 10]
121 Ops.LOAD dtypes.u64 [120]
122 Ops.REFPARAM dtypes.f32 [0, 121] ParamArg(slot=2, dtype=dtypes.f32)
123 Ops.SHRINK dtypes.f32 [122, 5, 10]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.INDEX dtypes.f32 [124, 5]
126 Ops.INDEX dtypes.f32 [124, 31]
127 Ops.INDEX dtypes.f32 [122, 10]
128 Ops.LOAD dtypes.f32 [127]
129 Ops.STACK dtypes.f32 [125, 126, 128]
130 Ops.SUB dtypes.f32 [119, 129]
131 Ops.LOAD dtypes.f32 [106]
132 Ops.MULACC dtypes.f32 [130, 130, 131]
133 Ops.STORE dtypes.void [106, 132]
134 Ops.AFTER dtypes.void [13, 133]
135 Ops.END dtypes.void [134, 104]
136 Ops.AFTER dtypes.f32 [12, 135]
137 Ops.SHRINK dtypes.f32 [136, 5, 14]
138 Ops.LOAD dtypes.f32 [137]
139 Ops.CONST dtypes.weakint [] -1
140 Ops.CAST dtypes.i32 [139] dtypes.i32
141 Ops.ADD dtypes.i32 [103, 140]
142 Ops.CAST dtypes.f32 [141] dtypes.f32
143 Ops.FDIV dtypes.f32 [53, 142]
144 Ops.MUL dtypes.f32 [138, 143]
145 Ops.INDEX dtypes.f32 [144, 5]
146 Ops.INDEX dtypes.f32 [144, 31]
147 Ops.STACK dtypes.f32 [145, 146]
148 Ops.STORE dtypes.void [98, 147]
149 Ops.INDEX dtypes.f32 [97, 10]
150 Ops.INDEX dtypes.f32 [144, 10]
151 Ops.STORE dtypes.void [149, 150]
152 Ops.PARAM dtypes.i32 [13] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
153 Ops.CONST dtypes.weakint [] 9
154 Ops.MUL dtypes.i32 [152, 153]
155 Ops.CONST dtypes.weakint [] 5
156 Ops.ADD dtypes.i32 [154, 155]
157 Ops.MUL dtypes.i32 [30, 152]
158 Ops.MUL dtypes.i32 [21, 157]
159 Ops.ADD dtypes.i32 [75, 158]
160 Ops.ADD dtypes.i32 [159, 158]
161 Ops.ADD dtypes.i32 [160, 158]
162 Ops.ADD dtypes.i32 [161, 21]
163 Ops.ADD dtypes.i32 [162, 73]
164 Ops.MUL dtypes.i32 [152, 75]
165 Ops.ADD dtypes.i32 [75, 164]
166 Ops.ADD dtypes.i32 [165, 75]
167 Ops.SINK dtypes.void [148, 148, 151] KernelInfo(name="r_3_i", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)),), estimates=Estimates(ops=%156, lds=%163, mem=%166), optimized=True)
168 Ops.LINEAR dtypes.void [92, 93, 0, 12, 100, 101, 99, 102, 103, 30, 31, 94, 107, 108, 9, 10, 120, 121, 122, 127, 128, 4, 5, 123, 124, 29, 109, 13, 125, 126, 129, 16, 17, 18, 14, 15, 19, 104, 110, 113, 114, 115, 116, 117, 118, 111, 112, 105, 106, 131, 119, 130, 132, 133, 134, 135, 95, 96, 136, 137, 138, 97, 139, 140, 141, 142, 52, 53, 143, 144, 145, 146, 147, 149, 150, 98, 151, 148, 167]
169 Ops.SOURCE dtypes.void [] "typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_3_i(unsigned char* restrict args_32) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_32))+6));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+1));\n  unsigned long val2 = (*(((unsigned long*)(args_32))+2));\n  float val3 = (*(((float*)(val2))+2));\n  float2 val4 = (*((float2*)((((float*)(val2))+0))));\n  *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    int alu1 = (Lidx0*3);\n    float val5 = (*(((float*)(val1))+(alu1+1)));\n    float val6 = (*(((float*)(val1))+(alu1+2)));\n    float val7 = (*(((float*)(val1))+alu1));\n    float3 alu2 = ((float3){val7,val5,val6}-(float3){val4[0],val4[1],val3});\n    *((float3*)((buf0+0))) = __builtin_elementwise_fma(alu2, alu2, (*((float3*)((buf0+0)))));\n  }\n  unsigned long val8 = (*(((unsigned long*)(args_32))+0));\n  float3 alu5 = ((*((float3*)((buf0+0))))*(1.0f/((float)((val0+-1)))));\n  *(((float*)(val8))+2) = alu5[2];\n  *((float2*)((((float*)(val8))+0))) = ((float2)__builtin_shufflevector(alu5, alu5, 0, 1));\n}\n"
170 Ops.BINARY dtypes.u8 [] b"typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_3_i(unsigned char* restrict args_32) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_32))+6));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+1));\n  unsigned long val2 = (*(((unsigned long*)(args_32))+2));\n  float val3 = (*(((float*)(val2))+2));\n  float2 val4 = (*((float2*)((((float*)(val2))+0))));\n  *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    int alu1 = (Lidx0*3);\n    float val5 = (*(((float*)(val1))+(alu1+1)));\n    float val6 = (*(((float*)(val1))+(alu1+2)));\n    float val7 = (*(((float*)(val1))+alu1));\n    float3 alu2 = ((float3){val7,val5,val6}-(float3){val4[0],val4[1],val3});\n    *((float3*)((buf0+0))) = __builtin_elementwise_fma(alu2, alu2, (*((float3*)((buf0+0)))));\n  }\n  unsigned long val8 = (*(((unsigned long*)(args_32))+0));\n  float3 alu5 = ((*((float3*)((buf0+0))))*(1.0f/((float)((val0+-1)))));\n  *(((float*)(val8))+2) = alu5[2];\n  *((float2*)((((float*)(val8))+0))) = ((float2)__builtin_shufflevector(alu5, alu5, 0, 1));\n}\n"
171 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
172 Ops.PROGRAM dtypes.void [167, 168, 169, 170] ProgramInfo(params=(%83, %84, %171, %152), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
173 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
174 Ops.CALL dtypes.void [172, 173, 90, 89] CallInfo()
175 Ops.LINEAR dtypes.void [91, 174]

