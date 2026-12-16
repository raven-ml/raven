# tolk D25 D80 D141 D151 D515 golden=71454be753b90581ed35c41c42bf9943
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
11 Ops.CONST dtypes.weakint [] 6
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.i32 [10, 12]
14 Ops.LOAD dtypes.i32 [13]
15 Ops.CONST dtypes.weakint [] 7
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
26 Ops.CAST dtypes.i32 [23] dtypes.i32
27 Ops.SHRINK dtypes.f32 [25, 6, 26]
28 Ops.CONST dtypes.weakfloat [] 0.0
29 Ops.CAST dtypes.f32 [28] dtypes.f32
30 Ops.STACK dtypes.f32 [29, 29, 29]
31 Ops.STORE dtypes.void [27, 30]
32 Ops.CONST dtypes.weakint [] 8
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.INDEX dtypes.i32 [10, 33]
35 Ops.LOAD dtypes.i32 [34]
36 Ops.AFTER dtypes.i32 [35, 20]
37 Ops.RANGE dtypes.i32 [36] (AxisType.WEAK, 0)
38 Ops.AFTER dtypes.f32 [24, 31, 37]
39 Ops.SHRINK dtypes.f32 [38, 6, 26]
40 Ops.CONST dtypes.weakint [] 30
41 Ops.CONST dtypes.weakint [] 1
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.INDEX dtypes.u64 [4, 42]
44 Ops.LOAD dtypes.u64 [43]
45 Ops.REFPARAM dtypes.f32 [40, 44] ParamArg(slot=1, dtype=dtypes.f32)
46 Ops.INDEX dtypes.f32 [45, 37]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.CONST dtypes.weakint [] 10
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.ADD dtypes.i32 [37, 49]
51 Ops.INDEX dtypes.f32 [45, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CONST dtypes.weakint [] 20
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.ADD dtypes.i32 [37, 54]
56 Ops.INDEX dtypes.f32 [45, 55]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.STACK dtypes.f32 [47, 52, 57]
59 Ops.CONST dtypes.weakint [] 50
60 Ops.CONST dtypes.weakint [] 2
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.INDEX dtypes.u64 [4, 61]
63 Ops.LOAD dtypes.u64 [62]
64 Ops.REFPARAM dtypes.f32 [59, 63] ParamArg(slot=2, dtype=dtypes.f32)
65 Ops.CONST dtypes.weakint [] 5
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.MUL dtypes.i32 [37, 66]
68 Ops.ADD dtypes.i32 [67, 21]
69 Ops.INDEX dtypes.f32 [64, 68]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.STACK dtypes.f32 [70, 70, 70]
72 Ops.LOAD dtypes.f32 [39]
73 Ops.MULACC dtypes.f32 [58, 71, 72]
74 Ops.STORE dtypes.void [39, 73]
75 Ops.AFTER dtypes.void [0, 74]
76 Ops.END dtypes.void [75, 37]
77 Ops.AFTER dtypes.f32 [24, 76]
78 Ops.SHRINK dtypes.f32 [77, 6, 26]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.INDEX dtypes.f32 [79, 6]
81 Ops.STORE dtypes.void [22, 80]
82 Ops.ADD dtypes.i32 [21, 66]
83 Ops.INDEX dtypes.f32 [9, 82]
84 Ops.INDEX dtypes.f32 [79, 42]
85 Ops.STORE dtypes.void [83, 84]
86 Ops.ADD dtypes.i32 [21, 49]
87 Ops.INDEX dtypes.f32 [9, 86]
88 Ops.INDEX dtypes.f32 [79, 61]
89 Ops.STORE dtypes.void [87, 88]
90 Ops.AFTER dtypes.void [0, 81, 85, 89]
91 Ops.END dtypes.void [90, 20]
92 Ops.PARAM dtypes.i32 [0] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
93 Ops.MUL dtypes.i32 [92, 40]
94 Ops.CONST dtypes.weakint [] 80
95 Ops.MUL dtypes.i32 [92, 94]
96 Ops.CONST dtypes.weakint [] 60
97 Ops.ADD dtypes.i32 [95, 96]
98 Ops.MUL dtypes.i32 [92, 53]
99 Ops.CONST dtypes.weakint [] -1
100 Ops.XOR dtypes.i32 [98, 99]
101 Ops.CONST dtypes.weakint [] -121
102 Ops.MAX dtypes.i32 [100, 101]
103 Ops.XOR dtypes.i32 [102, 99]
104 Ops.ADD dtypes.i32 [103, 98]
105 Ops.XOR dtypes.i32 [104, 99]
106 Ops.MAX dtypes.i32 [105, 101]
107 Ops.XOR dtypes.i32 [106, 99]
108 Ops.ADD dtypes.i32 [107, 98]
109 Ops.XOR dtypes.i32 [108, 99]
110 Ops.MAX dtypes.i32 [109, 101]
111 Ops.XOR dtypes.i32 [110, 99]
112 Ops.ADD dtypes.i32 [111, 98]
113 Ops.ADD dtypes.i32 [112, 96]
114 Ops.SINK dtypes.void [91] KernelInfo(name="r_5_3_i", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)),), estimates=Estimates(ops=%93, lds=%97, mem=%113), optimized=True, split=(5, 3, 4))
115 Ops.LINEAR dtypes.void [2, 3, 23, 24, 11, 12, 10, 13, 14, 15, 16, 17, 18, 32, 33, 34, 35, 5, 6, 4, 7, 8, 41, 42, 43, 44, 60, 61, 62, 63, 1, 9, 40, 45, 59, 64, 0, 28, 29, 30, 48, 49, 53, 54, 26, 65, 66, 19, 20, 36, 21, 25, 27, 31, 37, 50, 51, 52, 55, 56, 57, 46, 47, 67, 68, 69, 70, 38, 39, 72, 58, 71, 73, 74, 75, 76, 77, 78, 79, 22, 86, 87, 82, 83, 80, 84, 88, 81, 89, 85, 90, 91, 114]
116 Ops.SOURCE dtypes.void [] "typedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_5_3_i(unsigned char* restrict args_48) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_48))+6));\n  int val1 = (*(((int*)(args_48))+7));\n  int val2 = (*(((int*)(args_48))+8));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+0));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+2));\n  for (int Lidx2 = 0; Lidx2 < (val1-val0); Lidx2++) {\n    int alu0 = (val0+Lidx2);\n    *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n    for (int Lidx0 = 0; Lidx0 < val2; Lidx0++) {\n      float val6 = (*(((float*)(val4))+(Lidx0+10)));\n      float val7 = (*(((float*)(val4))+(Lidx0+20)));\n      float val8 = (*(((float*)(val4))+Lidx0));\n      float val9 = (*(((float*)(val5))+((Lidx0*5)+alu0)));\n      *((float3*)((buf0+0))) = __builtin_elementwise_fma((float3){val8,val6,val7}, (float3){val9,val9,val9}, (*((float3*)((buf0+0)))));\n    }\n    float3 val10 = (*((float3*)((buf0+0))));\n    *(((float*)(val3))+alu0) = val10[0];\n    *(((float*)(val3))+(alu0+10)) = val10[2];\n    *(((float*)(val3))+(alu0+5)) = val10[1];\n  }\n}\n"
117 Ops.BINARY dtypes.u8 [] b"typedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_5_3_i(unsigned char* restrict args_48) {\n  float buf0[4];\n  int val0 = (*(((int*)(args_48))+6));\n  int val1 = (*(((int*)(args_48))+7));\n  int val2 = (*(((int*)(args_48))+8));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+0));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+2));\n  for (int Lidx2 = 0; Lidx2 < (val1-val0); Lidx2++) {\n    int alu0 = (val0+Lidx2);\n    *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n    for (int Lidx0 = 0; Lidx0 < val2; Lidx0++) {\n      float val6 = (*(((float*)(val4))+(Lidx0+10)));\n      float val7 = (*(((float*)(val4))+(Lidx0+20)));\n      float val8 = (*(((float*)(val4))+Lidx0));\n      float val9 = (*(((float*)(val5))+((Lidx0*5)+alu0)));\n      *((float3*)((buf0+0))) = __builtin_elementwise_fma((float3){val8,val6,val7}, (float3){val9,val9,val9}, (*((float3*)((buf0+0)))));\n    }\n    float3 val10 = (*((float3*)((buf0+0))));\n    *(((float*)(val3))+alu0) = val10[0];\n    *(((float*)(val3))+(alu0+10)) = val10[2];\n    *(((float*)(val3))+(alu0+5)) = val10[1];\n  }\n}\n"
118 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
119 Ops.PARAM dtypes.f32 [40] ParamArg(slot=1, dtype=dtypes.f32)
120 Ops.PARAM dtypes.f32 [59] ParamArg(slot=2, dtype=dtypes.f32)
121 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_lo", addrspace=AddrSpace.ALU)
122 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_hi", addrspace=AddrSpace.ALU)
123 Ops.PROGRAM dtypes.void [114, 115, 116, 117] ProgramInfo(global_size=(5, 1, 1), params=(%118, %119, %120, %121, %122, %92), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
124 Ops.CONST dtypes.weakint [] 256
125 Ops.ALLOC dtypes.i8 [124] ParamArg(slot=7, dtype=dtypes.i8, device="CPU")
126 Ops.SHRINK dtypes.i8 [125, 5, 96]
127 Ops.BITCAST dtypes.f32 [126] dtypes.f32
128 Ops.PARAM dtypes.f32 [40] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
129 Ops.PARAM dtypes.f32 [59] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
130 Ops.CALL dtypes.void [123, 127, 128, 129] CallInfo()
131 Ops.CONST dtypes.weakint [] 32
132 Ops.PARAM dtypes.u8 [131] ParamArg(slot=0, dtype=dtypes.u8, name="args")
133 Ops.BITCAST dtypes.u64 [132] dtypes.u64
134 Ops.INDEX dtypes.u64 [133, 6]
135 Ops.LOAD dtypes.u64 [134]
136 Ops.REFPARAM dtypes.f32 [1, 135] ParamArg(slot=0, dtype=dtypes.f32)
137 Ops.BITCAST dtypes.i32 [132] dtypes.i32
138 Ops.CONST dtypes.weakint [] 4
139 Ops.CAST dtypes.i32 [138] dtypes.i32
140 Ops.INDEX dtypes.i32 [137, 139]
141 Ops.LOAD dtypes.i32 [140]
142 Ops.INDEX dtypes.i32 [137, 66]
143 Ops.LOAD dtypes.i32 [142]
144 Ops.SUB dtypes.i32 [143, 141]
145 Ops.RANGE dtypes.i32 [144] (AxisType.WEAK, 0)
146 Ops.ADD dtypes.i32 [141, 145]
147 Ops.INDEX dtypes.f32 [136, 146]
148 Ops.INDEX dtypes.u64 [133, 42]
149 Ops.LOAD dtypes.u64 [148]
150 Ops.REFPARAM dtypes.f32 [1, 149] ParamArg(slot=1, dtype=dtypes.f32)
151 Ops.INDEX dtypes.f32 [150, 146]
152 Ops.LOAD dtypes.f32 [151]
153 Ops.CONST dtypes.weakfloat [] 2.0
154 Ops.CAST dtypes.f32 [153] dtypes.f32
155 Ops.MUL dtypes.f32 [152, 154]
156 Ops.STORE dtypes.void [147, 155]
157 Ops.END dtypes.void [156, 145]
158 Ops.SINK dtypes.void [157] KernelInfo(name="E_15", estimates=Estimates(ops=15, lds=120, mem=120), optimized=True, split=(15, 2, 3))
159 Ops.LINEAR dtypes.void [131, 132, 138, 139, 137, 140, 141, 65, 66, 142, 143, 5, 6, 133, 134, 135, 41, 42, 148, 149, 1, 136, 150, 153, 154, 144, 145, 146, 151, 152, 147, 155, 156, 157, 158]
160 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_15(unsigned char* restrict args_32) {\n  int val0 = (*(((int*)(args_32))+4));\n  int val1 = (*(((int*)(args_32))+5));\n  unsigned long val2 = (*(((unsigned long*)(args_32))+0));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val1-val0); Lidx0++) {\n    int alu0 = (val0+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val2))+alu0) = (val4*2.0f);\n  }\n}\n"
161 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_15(unsigned char* restrict args_32) {\n  int val0 = (*(((int*)(args_32))+4));\n  int val1 = (*(((int*)(args_32))+5));\n  unsigned long val2 = (*(((unsigned long*)(args_32))+0));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val1-val0); Lidx0++) {\n    int alu0 = (val0+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val2))+alu0) = (val4*2.0f);\n  }\n}\n"
162 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
163 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 15), name="block_lo", addrspace=AddrSpace.ALU)
164 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 15), name="block_hi", addrspace=AddrSpace.ALU)
165 Ops.PROGRAM dtypes.void [158, 159, 160, 161] ProgramInfo(global_size=(15, 1, 1), params=(%118, %162, %163, %164), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
166 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
167 Ops.CALL dtypes.void [165, 166, 127] CallInfo()
168 Ops.LINEAR dtypes.void [130, 167]

