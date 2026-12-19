# tolk D25 D141 D151 D515 golden=62dadbc091e5f5203a9658ee572a111b
0 Ops.CONST dtypes.weakint [] 3
1 Ops.CONST dtypes.weakint [] 32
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
12 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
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
54 Ops.CONST dtypes.weakint [] 5
55 Ops.CAST dtypes.i32 [54] dtypes.i32
56 Ops.INDEX dtypes.i32 [20, 55]
57 Ops.LOAD dtypes.i32 [56]
58 Ops.CAST dtypes.f32 [57] dtypes.f32
59 Ops.FDIV dtypes.f32 [53, 58]
60 Ops.MUL dtypes.f32 [51, 59]
61 Ops.NEG dtypes.f32 [60]
62 Ops.INDEX dtypes.f32 [61, 5]
63 Ops.INDEX dtypes.f32 [61, 31]
64 Ops.STACK dtypes.f32 [62, 63]
65 Ops.STORE dtypes.void [11, 64]
66 Ops.INDEX dtypes.f32 [8, 10]
67 Ops.INDEX dtypes.f32 [61, 10]
68 Ops.STORE dtypes.void [66, 67]
69 Ops.PARAM dtypes.i32 [13] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
70 Ops.MUL dtypes.i32 [69, 0]
71 Ops.CONST dtypes.weakint [] 7
72 Ops.ADD dtypes.i32 [70, 71]
73 Ops.MUL dtypes.i32 [30, 69]
74 Ops.MUL dtypes.i32 [21, 73]
75 Ops.ADD dtypes.i32 [4, 74]
76 Ops.ADD dtypes.i32 [75, 74]
77 Ops.ADD dtypes.i32 [76, 74]
78 Ops.CONST dtypes.weakint [] 8
79 Ops.ADD dtypes.i32 [77, 78]
80 Ops.ADD dtypes.i32 [79, 21]
81 Ops.CONST dtypes.weakint [] 12
82 Ops.MUL dtypes.i32 [69, 81]
83 Ops.ADD dtypes.i32 [4, 82]
84 Ops.ADD dtypes.i32 [83, 81]
85 Ops.SINK dtypes.void [65, 65, 68] KernelInfo(name="r_3_p2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)),), estimates=Estimates(ops=%72, lds=%80, mem=%84), optimized=True)
86 Ops.LINEAR dtypes.void [1, 2, 0, 12, 20, 21, 22, 23, 24, 3, 30, 31, 32, 33, 4, 5, 9, 10, 13, 14, 15, 16, 17, 18, 29, 34, 19, 25, 26, 27, 28, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 6, 7, 49, 50, 51, 54, 55, 56, 57, 8, 11, 52, 53, 58, 59, 60, 61, 62, 63, 64, 66, 67, 65, 68, 85]
87 Ops.SOURCE dtypes.void [] "typedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\ntypedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void r_3_p2(unsigned char* restrict args_32) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_32))+4));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+1));\n  *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    int alu1 = (Lidx0*3);\n    float val2 = (*(((float*)(val1))+alu1));\n    float val3 = (*(((float*)(val1))+(alu1+1)));\n    float val4 = (*(((float*)(val1))+(alu1+2)));\n    *((float3*)((buf0+0))) = ((*((float3*)((buf0+0))))+(float3){val2,val3,val4});\n  }\n  unsigned long val5 = (*(((unsigned long*)(args_32))+0));\n  int val6 = (*(((int*)(args_32))+5));\n  float3 alu4 = (-((*((float3*)((buf0+0))))*(1.0f/((float)(val6)))));\n  *((float2*)((((float*)(val5))+0))) = ((float2)__builtin_shufflevector(alu4, alu4, 0, 1));\n  *(((float*)(val5))+2) = alu4[2];\n}\n"
88 Ops.BINARY dtypes.u8 [] b"typedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\ntypedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void r_3_p2(unsigned char* restrict args_32) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_32))+4));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+1));\n  *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    int alu1 = (Lidx0*3);\n    float val2 = (*(((float*)(val1))+alu1));\n    float val3 = (*(((float*)(val1))+(alu1+1)));\n    float val4 = (*(((float*)(val1))+(alu1+2)));\n    *((float3*)((buf0+0))) = ((*((float3*)((buf0+0))))+(float3){val2,val3,val4});\n  }\n  unsigned long val5 = (*(((unsigned long*)(args_32))+0));\n  int val6 = (*(((int*)(args_32))+5));\n  float3 alu4 = (-((*((float3*)((buf0+0))))*(1.0f/((float)(val6)))));\n  *((float2*)((((float*)(val5))+0))) = ((float2)__builtin_shufflevector(alu4, alu4, 0, 1));\n  *(((float*)(val5))+2) = alu4[2];\n}\n"
89 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
90 Ops.PARAM dtypes.f32 [29] ParamArg(slot=1, dtype=dtypes.f32)
91 Ops.PARAM dtypes.i32 [13] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
92 Ops.PROGRAM dtypes.void [85, 86, 87, 88] ProgramInfo(params=(%89, %90, %69, %91), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
93 Ops.CONST dtypes.weakint [] 256
94 Ops.ALLOC dtypes.i8 [93] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
95 Ops.SHRINK dtypes.i8 [94, 4, 81]
96 Ops.BITCAST dtypes.f32 [95] dtypes.f32
97 Ops.PARAM dtypes.f32 [29] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
98 Ops.PARAM dtypes.weakint [13] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
99 Ops.CALL dtypes.void [92, 96, 97, 98, 98] CallInfo()
100 Ops.CONST dtypes.weakint [] 40
101 Ops.PARAM dtypes.u8 [100] ParamArg(slot=0, dtype=dtypes.u8, name="args")
102 Ops.BITCAST dtypes.u64 [101] dtypes.u64
103 Ops.INDEX dtypes.u64 [102, 5]
104 Ops.LOAD dtypes.u64 [103]
105 Ops.REFPARAM dtypes.f32 [0, 104] ParamArg(slot=0, dtype=dtypes.f32)
106 Ops.SHRINK dtypes.f32 [105, 5, 10]
107 Ops.BITCAST dtypes.i32 [101] dtypes.i32
108 Ops.INDEX dtypes.i32 [107, 22]
109 Ops.LOAD dtypes.i32 [108]
110 Ops.RANGE dtypes.i32 [109] (AxisType.WEAK, 0)
111 Ops.AFTER dtypes.f32 [12, 19, 110]
112 Ops.SHRINK dtypes.f32 [111, 5, 14]
113 Ops.INDEX dtypes.u64 [102, 31]
114 Ops.LOAD dtypes.u64 [113]
115 Ops.REFPARAM dtypes.f32 [29, 114] ParamArg(slot=1, dtype=dtypes.f32)
116 Ops.MUL dtypes.i32 [110, 14]
117 Ops.INDEX dtypes.f32 [115, 116]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.ADD dtypes.i32 [116, 31]
120 Ops.INDEX dtypes.f32 [115, 119]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.ADD dtypes.i32 [116, 10]
123 Ops.INDEX dtypes.f32 [115, 122]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.STACK dtypes.f32 [118, 121, 124]
126 Ops.INDEX dtypes.u64 [102, 14]
127 Ops.LOAD dtypes.u64 [126]
128 Ops.REFPARAM dtypes.f32 [0, 127] ParamArg(slot=3, dtype=dtypes.f32)
129 Ops.SHRINK dtypes.f32 [128, 5, 10]
130 Ops.LOAD dtypes.f32 [129]
131 Ops.INDEX dtypes.f32 [130, 5]
132 Ops.INDEX dtypes.f32 [130, 31]
133 Ops.INDEX dtypes.f32 [128, 10]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.STACK dtypes.f32 [131, 132, 134]
136 Ops.ADD dtypes.f32 [125, 135]
137 Ops.LOAD dtypes.f32 [112]
138 Ops.MULACC dtypes.f32 [136, 136, 137]
139 Ops.STORE dtypes.void [112, 138]
140 Ops.AFTER dtypes.void [13, 139]
141 Ops.END dtypes.void [140, 110]
142 Ops.AFTER dtypes.f32 [12, 141]
143 Ops.SHRINK dtypes.f32 [142, 5, 14]
144 Ops.LOAD dtypes.f32 [143]
145 Ops.CAST dtypes.i32 [78] dtypes.i32
146 Ops.INDEX dtypes.i32 [107, 145]
147 Ops.LOAD dtypes.i32 [146]
148 Ops.CONST dtypes.weakint [] -1
149 Ops.CAST dtypes.i32 [148] dtypes.i32
150 Ops.ADD dtypes.i32 [147, 149]
151 Ops.CAST dtypes.f32 [150] dtypes.f32
152 Ops.FDIV dtypes.f32 [53, 151]
153 Ops.MUL dtypes.f32 [144, 152]
154 Ops.INDEX dtypes.f32 [153, 5]
155 Ops.INDEX dtypes.f32 [153, 31]
156 Ops.STACK dtypes.f32 [154, 155]
157 Ops.STORE dtypes.void [106, 156]
158 Ops.INDEX dtypes.f32 [105, 10]
159 Ops.INDEX dtypes.f32 [153, 10]
160 Ops.STORE dtypes.void [158, 159]
161 Ops.CONST dtypes.weakint [] 9
162 Ops.MUL dtypes.i32 [69, 161]
163 Ops.ADD dtypes.i32 [162, 54]
164 Ops.ADD dtypes.i32 [81, 74]
165 Ops.ADD dtypes.i32 [164, 74]
166 Ops.ADD dtypes.i32 [165, 74]
167 Ops.ADD dtypes.i32 [166, 78]
168 Ops.ADD dtypes.i32 [167, 21]
169 Ops.ADD dtypes.i32 [81, 82]
170 Ops.ADD dtypes.i32 [169, 81]
171 Ops.SINK dtypes.void [157, 157, 160] KernelInfo(name="r_3_p2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)),), estimates=Estimates(ops=%163, lds=%168, mem=%170), optimized=True)
172 Ops.LINEAR dtypes.void [100, 101, 0, 12, 107, 21, 22, 108, 109, 102, 30, 31, 113, 114, 14, 126, 127, 4, 5, 9, 10, 128, 129, 130, 133, 134, 13, 15, 16, 17, 18, 29, 115, 131, 132, 135, 19, 110, 116, 117, 118, 119, 120, 121, 122, 123, 124, 111, 112, 137, 125, 136, 138, 139, 140, 141, 103, 104, 142, 143, 144, 78, 145, 146, 147, 105, 106, 52, 53, 148, 149, 150, 151, 152, 153, 154, 155, 156, 158, 159, 157, 160, 171]
173 Ops.SOURCE dtypes.void [] "typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_3_p2(unsigned char* restrict args_40) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_40))+4));\n  unsigned long val1 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val2 = (*(((unsigned long*)(args_40))+3));\n  float2 val3 = (*((float2*)((((float*)(val2))+0))));\n  float val4 = (*(((float*)(val2))+2));\n  *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    int alu1 = (Lidx0*3);\n    float val5 = (*(((float*)(val1))+alu1));\n    float val6 = (*(((float*)(val1))+(alu1+1)));\n    float val7 = (*(((float*)(val1))+(alu1+2)));\n    float3 alu2 = ((float3){val5,val6,val7}+(float3){val3[0],val3[1],val4});\n    *((float3*)((buf0+0))) = __builtin_elementwise_fma(alu2, alu2, (*((float3*)((buf0+0)))));\n  }\n  unsigned long val8 = (*(((unsigned long*)(args_40))+0));\n  int val9 = (*(((int*)(args_40))+8));\n  float3 alu5 = ((*((float3*)((buf0+0))))*(1.0f/((float)((val9+-1)))));\n  *((float2*)((((float*)(val8))+0))) = ((float2)__builtin_shufflevector(alu5, alu5, 0, 1));\n  *(((float*)(val8))+2) = alu5[2];\n}\n"
174 Ops.BINARY dtypes.u8 [] b"typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_3_p2(unsigned char* restrict args_40) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_40))+4));\n  unsigned long val1 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val2 = (*(((unsigned long*)(args_40))+3));\n  float2 val3 = (*((float2*)((((float*)(val2))+0))));\n  float val4 = (*(((float*)(val2))+2));\n  *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    int alu1 = (Lidx0*3);\n    float val5 = (*(((float*)(val1))+alu1));\n    float val6 = (*(((float*)(val1))+(alu1+1)));\n    float val7 = (*(((float*)(val1))+(alu1+2)));\n    float3 alu2 = ((float3){val5,val6,val7}+(float3){val3[0],val3[1],val4});\n    *((float3*)((buf0+0))) = __builtin_elementwise_fma(alu2, alu2, (*((float3*)((buf0+0)))));\n  }\n  unsigned long val8 = (*(((unsigned long*)(args_40))+0));\n  int val9 = (*(((int*)(args_40))+8));\n  float3 alu5 = ((*((float3*)((buf0+0))))*(1.0f/((float)((val9+-1)))));\n  *((float2*)((((float*)(val8))+0))) = ((float2)__builtin_shufflevector(alu5, alu5, 0, 1));\n  *(((float*)(val8))+2) = alu5[2];\n}\n"
175 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
176 Ops.PARAM dtypes.i32 [13] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
177 Ops.PROGRAM dtypes.void [171, 172, 173, 174] ProgramInfo(params=(%89, %90, %69, %175, %176), globals=(0, 1, 3), outs=(0,), ins=(1, 3), target=Target(device="CPU", arch="x86_64,x86-64"))
178 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
179 Ops.CALL dtypes.void [177, 178, 97, 98, 96, 98] CallInfo()
180 Ops.LINEAR dtypes.void [99, 179]

