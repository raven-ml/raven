# tolk D25 D80 D141 D151 golden=9ed36cb049e35dd41147b3d06eaaa103
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 15
2 Ops.CONST dtypes.weakint [] 48
3 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
4 Ops.BITCAST dtypes.u64 [3] dtypes.u64
5 Ops.CONST dtypes.weakint [] 0
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.INDEX dtypes.u64 [4, 6]
8 Ops.LOAD dtypes.u64 [7]
9 Ops.REFPARAM dtypes.f32 [1, 8] ParamArg(slot=0, dtype=dtypes.f32)
10 Ops.BITCAST dtypes.i32 [3] dtypes.i32
11 Ops.CONST dtypes.weakint [] 8
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.i32 [10, 12]
14 Ops.LOAD dtypes.i32 [13]
15 Ops.CONST dtypes.weakint [] 9
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.i32 [10, 16]
18 Ops.LOAD dtypes.i32 [17]
19 Ops.SUB dtypes.i32 [18, 14]
20 Ops.RANGE dtypes.i32 [19] (AxisType.WEAK, 2)
21 Ops.ADD dtypes.i32 [14, 20]
22 Ops.INDEX dtypes.f32 [9, 21]
23 Ops.CONST dtypes.weakint [] 3
24 Ops.BUFFER dtypes.f32 [23] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
25 Ops.AFTER dtypes.f32 [24, 21]
26 Ops.CONST dtypes.weakint [] 2
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHRINK dtypes.f32 [25, 6, 27]
29 Ops.CONST dtypes.weakfloat [] 0.0
30 Ops.CAST dtypes.f32 [29] dtypes.f32
31 Ops.STACK dtypes.f32 [30, 30]
32 Ops.STORE dtypes.void [28, 31]
33 Ops.INDEX dtypes.f32 [25, 27]
34 Ops.STORE dtypes.void [33, 30]
35 Ops.CONST dtypes.weakint [] 4
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.INDEX dtypes.i32 [10, 36]
38 Ops.LOAD dtypes.i32 [37]
39 Ops.AFTER dtypes.i32 [38, 20]
40 Ops.RANGE dtypes.i32 [39] (AxisType.WEAK, 0)
41 Ops.AFTER dtypes.f32 [24, 32, 34, 40]
42 Ops.SHRINK dtypes.f32 [41, 6, 27]
43 Ops.CONST dtypes.weakint [] 30
44 Ops.CONST dtypes.weakint [] 1
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.INDEX dtypes.u64 [4, 45]
47 Ops.LOAD dtypes.u64 [46]
48 Ops.REFPARAM dtypes.f32 [43, 47] ParamArg(slot=1, dtype=dtypes.f32)
49 Ops.INDEX dtypes.f32 [48, 40]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.CONST dtypes.weakint [] 10
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.ADD dtypes.i32 [40, 52]
54 Ops.INDEX dtypes.f32 [48, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.CONST dtypes.weakint [] 20
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.ADD dtypes.i32 [40, 57]
59 Ops.INDEX dtypes.f32 [48, 58]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.STACK dtypes.f32 [50, 55, 60]
62 Ops.CONST dtypes.weakint [] 50
63 Ops.CAST dtypes.i32 [23] dtypes.i32
64 Ops.INDEX dtypes.u64 [4, 63]
65 Ops.LOAD dtypes.u64 [64]
66 Ops.REFPARAM dtypes.f32 [62, 65] ParamArg(slot=3, dtype=dtypes.f32)
67 Ops.CONST dtypes.weakint [] 5
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.MUL dtypes.i32 [40, 68]
70 Ops.ADD dtypes.i32 [69, 21]
71 Ops.INDEX dtypes.f32 [66, 70]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.STACK dtypes.f32 [72, 72, 72]
74 Ops.LOAD dtypes.f32 [42]
75 Ops.INDEX dtypes.f32 [74, 6]
76 Ops.INDEX dtypes.f32 [74, 45]
77 Ops.INDEX dtypes.f32 [41, 27]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.STACK dtypes.f32 [75, 76, 78]
80 Ops.MULACC dtypes.f32 [61, 73, 79]
81 Ops.INDEX dtypes.f32 [80, 6]
82 Ops.INDEX dtypes.f32 [80, 45]
83 Ops.STACK dtypes.f32 [81, 82]
84 Ops.STORE dtypes.void [42, 83]
85 Ops.INDEX dtypes.f32 [80, 27]
86 Ops.STORE dtypes.void [77, 85]
87 Ops.AFTER dtypes.void [0, 84, 86]
88 Ops.END dtypes.void [87, 40]
89 Ops.AFTER dtypes.f32 [24, 88]
90 Ops.SHRINK dtypes.f32 [89, 6, 27]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.INDEX dtypes.f32 [91, 6]
93 Ops.STORE dtypes.void [22, 92]
94 Ops.ADD dtypes.i32 [21, 68]
95 Ops.INDEX dtypes.f32 [9, 94]
96 Ops.INDEX dtypes.f32 [91, 45]
97 Ops.STORE dtypes.void [95, 96]
98 Ops.ADD dtypes.i32 [21, 52]
99 Ops.INDEX dtypes.f32 [9, 98]
100 Ops.INDEX dtypes.f32 [89, 27]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.STORE dtypes.void [99, 101]
103 Ops.AFTER dtypes.void [0, 93, 97, 102]
104 Ops.END dtypes.void [103, 20]
105 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
106 Ops.MUL dtypes.i32 [105, 43]
107 Ops.CONST dtypes.weakint [] 80
108 Ops.MUL dtypes.i32 [105, 107]
109 Ops.CONST dtypes.weakint [] 60
110 Ops.ADD dtypes.i32 [108, 109]
111 Ops.MUL dtypes.i32 [105, 56]
112 Ops.CONST dtypes.weakint [] -1
113 Ops.XOR dtypes.i32 [111, 112]
114 Ops.CONST dtypes.weakint [] -121
115 Ops.MAX dtypes.i32 [113, 114]
116 Ops.XOR dtypes.i32 [115, 112]
117 Ops.ADD dtypes.i32 [116, 111]
118 Ops.XOR dtypes.i32 [117, 112]
119 Ops.MAX dtypes.i32 [118, 114]
120 Ops.XOR dtypes.i32 [119, 112]
121 Ops.ADD dtypes.i32 [120, 111]
122 Ops.XOR dtypes.i32 [121, 112]
123 Ops.MAX dtypes.i32 [122, 114]
124 Ops.XOR dtypes.i32 [123, 112]
125 Ops.ADD dtypes.i32 [124, 111]
126 Ops.ADD dtypes.i32 [125, 109]
127 Ops.SINK dtypes.void [104] KernelInfo(name="r_5_3_p2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)),), estimates=Estimates(ops=%106, lds=%110, mem=%126), optimized=True, split=(5, 4, 5))
128 Ops.LINEAR dtypes.void [2, 3, 23, 24, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 35, 36, 37, 38, 44, 45, 46, 47, 63, 64, 65, 0, 1, 9, 19, 26, 27, 29, 30, 31, 43, 48, 51, 52, 56, 57, 62, 66, 67, 68, 20, 21, 25, 28, 33, 39, 32, 34, 40, 49, 50, 53, 54, 55, 58, 59, 60, 69, 70, 71, 72, 41, 42, 74, 77, 78, 61, 73, 75, 76, 79, 80, 81, 82, 83, 85, 84, 86, 87, 88, 89, 90, 91, 100, 101, 22, 92, 94, 95, 96, 98, 99, 93, 97, 102, 103, 104, 127]
129 Ops.SOURCE dtypes.void [] "typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_5_3_p2(unsigned char* restrict args_48) {\n  float buf0[3];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx2 = 0; Lidx2 < (val2-val1); Lidx2++) {\n    int alu0 = (val1+Lidx2);\n    *((float2*)((buf0+0))) = (float2){0.0f,0.0f};\n    *(buf0+2) = 0.0f;\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val6 = (*(((float*)(val4))+Lidx0));\n      float val7 = (*(((float*)(val4))+(Lidx0+10)));\n      float val8 = (*(((float*)(val4))+(Lidx0+20)));\n      float val9 = (*(((float*)(val5))+((Lidx0*5)+alu0)));\n      float2 val10 = (*((float2*)((buf0+0))));\n      float3 alu3 = __builtin_elementwise_fma((float3){val6,val7,val8}, (float3){val9,val9,val9}, (float3){val10[0],val10[1],(*(buf0+2))});\n      *((float2*)((buf0+0))) = ((float2)__builtin_shufflevector(alu3, alu3, 0, 1));\n      *(buf0+2) = alu3[2];\n    }\n    float2 val11 = (*((float2*)((buf0+0))));\n    *(((float*)(val0))+alu0) = val11[0];\n    *(((float*)(val0))+(alu0+5)) = val11[1];\n    *(((float*)(val0))+(alu0+10)) = (*(buf0+2));\n  }\n}\n"
130 Ops.BINARY dtypes.u8 [] b"typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_5_3_p2(unsigned char* restrict args_48) {\n  float buf0[3];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx2 = 0; Lidx2 < (val2-val1); Lidx2++) {\n    int alu0 = (val1+Lidx2);\n    *((float2*)((buf0+0))) = (float2){0.0f,0.0f};\n    *(buf0+2) = 0.0f;\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val6 = (*(((float*)(val4))+Lidx0));\n      float val7 = (*(((float*)(val4))+(Lidx0+10)));\n      float val8 = (*(((float*)(val4))+(Lidx0+20)));\n      float val9 = (*(((float*)(val5))+((Lidx0*5)+alu0)));\n      float2 val10 = (*((float2*)((buf0+0))));\n      float3 alu3 = __builtin_elementwise_fma((float3){val6,val7,val8}, (float3){val9,val9,val9}, (float3){val10[0],val10[1],(*(buf0+2))});\n      *((float2*)((buf0+0))) = ((float2)__builtin_shufflevector(alu3, alu3, 0, 1));\n      *(buf0+2) = alu3[2];\n    }\n    float2 val11 = (*((float2*)((buf0+0))));\n    *(((float*)(val0))+alu0) = val11[0];\n    *(((float*)(val0))+(alu0+5)) = val11[1];\n    *(((float*)(val0))+(alu0+10)) = (*(buf0+2));\n  }\n}\n"
131 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
132 Ops.PARAM dtypes.f32 [43] ParamArg(slot=1, dtype=dtypes.f32)
133 Ops.PARAM dtypes.f32 [62] ParamArg(slot=3, dtype=dtypes.f32)
134 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_lo", addrspace=AddrSpace.ALU)
135 Ops.PARAM dtypes.i32 [0] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_hi", addrspace=AddrSpace.ALU)
136 Ops.PROGRAM dtypes.void [127, 128, 129, 130] ProgramInfo(global_size=(5, 1, 1), params=(%131, %132, %105, %133, %134, %135), globals=(0, 1, 3), outs=(0,), ins=(1, 3), target=Target(device="CPU", arch="x86_64,x86-64"))
137 Ops.CONST dtypes.weakint [] 256
138 Ops.ALLOC dtypes.i8 [137] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
139 Ops.SHRINK dtypes.i8 [138, 5, 109]
140 Ops.BITCAST dtypes.f32 [139] dtypes.f32
141 Ops.PARAM dtypes.f32 [43] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
142 Ops.PARAM dtypes.weakint [0] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
143 Ops.PARAM dtypes.f32 [62] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
144 Ops.CALL dtypes.void [136, 140, 141, 142, 143] CallInfo()
145 Ops.CONST dtypes.weakint [] 32
146 Ops.PARAM dtypes.u8 [145] ParamArg(slot=0, dtype=dtypes.u8, name="args")
147 Ops.BITCAST dtypes.u64 [146] dtypes.u64
148 Ops.INDEX dtypes.u64 [147, 6]
149 Ops.LOAD dtypes.u64 [148]
150 Ops.REFPARAM dtypes.f32 [1, 149] ParamArg(slot=0, dtype=dtypes.f32)
151 Ops.BITCAST dtypes.i32 [146] dtypes.i32
152 Ops.INDEX dtypes.i32 [151, 36]
153 Ops.LOAD dtypes.i32 [152]
154 Ops.INDEX dtypes.i32 [151, 68]
155 Ops.LOAD dtypes.i32 [154]
156 Ops.SUB dtypes.i32 [155, 153]
157 Ops.RANGE dtypes.i32 [156] (AxisType.WEAK, 0)
158 Ops.ADD dtypes.i32 [153, 157]
159 Ops.INDEX dtypes.f32 [150, 158]
160 Ops.INDEX dtypes.u64 [147, 45]
161 Ops.LOAD dtypes.u64 [160]
162 Ops.REFPARAM dtypes.f32 [1, 161] ParamArg(slot=1, dtype=dtypes.f32)
163 Ops.INDEX dtypes.f32 [162, 158]
164 Ops.LOAD dtypes.f32 [163]
165 Ops.CONST dtypes.weakfloat [] 2.0
166 Ops.CAST dtypes.f32 [165] dtypes.f32
167 Ops.MUL dtypes.f32 [164, 166]
168 Ops.STORE dtypes.void [159, 167]
169 Ops.END dtypes.void [168, 157]
170 Ops.SINK dtypes.void [169] KernelInfo(name="E_15", estimates=Estimates(ops=15, lds=120, mem=120), optimized=True, split=(15, 2, 3))
171 Ops.LINEAR dtypes.void [145, 146, 147, 5, 6, 148, 149, 151, 35, 36, 152, 153, 67, 68, 154, 155, 44, 45, 160, 161, 1, 150, 156, 162, 165, 166, 157, 158, 163, 164, 159, 167, 168, 169, 170]
172 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_15(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4*2.0f);\n  }\n}\n"
173 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_15(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4*2.0f);\n  }\n}\n"
174 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
175 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 15), name="block_lo", addrspace=AddrSpace.ALU)
176 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 15), name="block_hi", addrspace=AddrSpace.ALU)
177 Ops.PROGRAM dtypes.void [170, 171, 172, 173] ProgramInfo(global_size=(15, 1, 1), params=(%131, %174, %175, %176), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
178 Ops.EXTERN dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
179 Ops.CALL dtypes.void [177, 178, 140] CallInfo()
180 Ops.LINEAR dtypes.void [144, 179]

