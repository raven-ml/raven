# tolk D25 D80 D141 D151 D515 golden=9ed36cb049e35dd41147b3d06eaaa103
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
24 Ops.BUFFER dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
25 Ops.AFTER dtypes.f32 [24, 21]
26 Ops.CAST dtypes.i32 [23] dtypes.i32
27 Ops.SHRINK dtypes.f32 [25, 6, 26]
28 Ops.CONST dtypes.weakfloat [] 0.0
29 Ops.CAST dtypes.f32 [28] dtypes.f32
30 Ops.STACK dtypes.f32 [29, 29, 29]
31 Ops.STORE dtypes.void [27, 30]
32 Ops.CONST dtypes.weakint [] 4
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
60 Ops.INDEX dtypes.u64 [4, 26]
61 Ops.LOAD dtypes.u64 [60]
62 Ops.REFPARAM dtypes.f32 [59, 61] ParamArg(slot=3, dtype=dtypes.f32)
63 Ops.CONST dtypes.weakint [] 5
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.MUL dtypes.i32 [37, 64]
66 Ops.ADD dtypes.i32 [65, 21]
67 Ops.INDEX dtypes.f32 [62, 66]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.STACK dtypes.f32 [68, 68, 68]
70 Ops.LOAD dtypes.f32 [39]
71 Ops.MULACC dtypes.f32 [58, 69, 70]
72 Ops.STORE dtypes.void [39, 71]
73 Ops.AFTER dtypes.void [0, 72]
74 Ops.END dtypes.void [73, 37]
75 Ops.AFTER dtypes.f32 [24, 74]
76 Ops.SHRINK dtypes.f32 [75, 6, 26]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.INDEX dtypes.f32 [77, 6]
79 Ops.STORE dtypes.void [22, 78]
80 Ops.ADD dtypes.i32 [21, 64]
81 Ops.INDEX dtypes.f32 [9, 80]
82 Ops.INDEX dtypes.f32 [77, 42]
83 Ops.STORE dtypes.void [81, 82]
84 Ops.ADD dtypes.i32 [21, 49]
85 Ops.INDEX dtypes.f32 [9, 84]
86 Ops.CONST dtypes.weakint [] 2
87 Ops.CAST dtypes.i32 [86] dtypes.i32
88 Ops.INDEX dtypes.f32 [77, 87]
89 Ops.STORE dtypes.void [85, 88]
90 Ops.AFTER dtypes.void [0, 79, 83, 89]
91 Ops.END dtypes.void [90, 20]
92 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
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
114 Ops.SINK dtypes.void [91] KernelInfo(name="r_5_3_p2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)),), estimates=Estimates(ops=%93, lds=%97, mem=%113), optimized=True, split=(5, 4, 5))
115 Ops.LINEAR dtypes.void [2, 3, 23, 24, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 32, 33, 34, 35, 41, 42, 43, 44, 26, 60, 61, 0, 1, 9, 19, 28, 29, 30, 40, 45, 48, 49, 53, 54, 59, 62, 63, 64, 86, 87, 20, 21, 25, 27, 36, 31, 37, 46, 47, 50, 51, 52, 55, 56, 57, 65, 66, 67, 68, 38, 39, 70, 58, 69, 71, 72, 73, 74, 75, 76, 77, 22, 78, 80, 81, 82, 84, 85, 88, 79, 83, 89, 90, 91, 114]
116 Ops.SOURCE dtypes.void [] "typedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_5_3_p2(unsigned char* restrict args_48) {\n  float buf0[4];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx2 = 0; Lidx2 < (val2-val1); Lidx2++) {\n    int alu0 = (val1+Lidx2);\n    *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val6 = (*(((float*)(val4))+Lidx0));\n      float val7 = (*(((float*)(val4))+(Lidx0+10)));\n      float val8 = (*(((float*)(val4))+(Lidx0+20)));\n      float val9 = (*(((float*)(val5))+((Lidx0*5)+alu0)));\n      *((float3*)((buf0+0))) = __builtin_elementwise_fma((float3){val6,val7,val8}, (float3){val9,val9,val9}, (*((float3*)((buf0+0)))));\n    }\n    float3 val10 = (*((float3*)((buf0+0))));\n    *(((float*)(val0))+alu0) = val10[0];\n    *(((float*)(val0))+(alu0+5)) = val10[1];\n    *(((float*)(val0))+(alu0+10)) = val10[2];\n  }\n}\n"
117 Ops.BINARY dtypes.u8 [] b"typedef float float3 __attribute__((aligned(4),ext_vector_type(3)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float3 tolk_lanes_fma(float3 a, float3 b, float3 c) { return (float3){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_5_3_p2(unsigned char* restrict args_48) {\n  float buf0[4];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx2 = 0; Lidx2 < (val2-val1); Lidx2++) {\n    int alu0 = (val1+Lidx2);\n    *((float3*)((buf0+0))) = (float3){0.0f,0.0f,0.0f};\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val6 = (*(((float*)(val4))+Lidx0));\n      float val7 = (*(((float*)(val4))+(Lidx0+10)));\n      float val8 = (*(((float*)(val4))+(Lidx0+20)));\n      float val9 = (*(((float*)(val5))+((Lidx0*5)+alu0)));\n      *((float3*)((buf0+0))) = __builtin_elementwise_fma((float3){val6,val7,val8}, (float3){val9,val9,val9}, (*((float3*)((buf0+0)))));\n    }\n    float3 val10 = (*((float3*)((buf0+0))));\n    *(((float*)(val0))+alu0) = val10[0];\n    *(((float*)(val0))+(alu0+5)) = val10[1];\n    *(((float*)(val0))+(alu0+10)) = val10[2];\n  }\n}\n"
118 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
119 Ops.PARAM dtypes.f32 [40] ParamArg(slot=1, dtype=dtypes.f32)
120 Ops.PARAM dtypes.f32 [59] ParamArg(slot=3, dtype=dtypes.f32)
121 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_lo", addrspace=AddrSpace.ALU)
122 Ops.PARAM dtypes.i32 [0] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_hi", addrspace=AddrSpace.ALU)
123 Ops.PROGRAM dtypes.void [114, 115, 116, 117] ProgramInfo(global_size=(5, 1, 1), params=(%118, %119, %92, %120, %121, %122), globals=(0, 1, 3), outs=(0,), ins=(1, 3), target=Target(device="CPU", arch="x86_64,x86-64"))
124 Ops.CONST dtypes.weakint [] 256
125 Ops.ALLOC dtypes.i8 [124] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
126 Ops.SHRINK dtypes.i8 [125, 5, 96]
127 Ops.BITCAST dtypes.f32 [126] dtypes.f32
128 Ops.PARAM dtypes.f32 [40] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
129 Ops.PARAM dtypes.weakint [0] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
130 Ops.PARAM dtypes.f32 [59] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
131 Ops.CALL dtypes.void [123, 127, 128, 129, 130] CallInfo()
132 Ops.CONST dtypes.weakint [] 32
133 Ops.PARAM dtypes.u8 [132] ParamArg(slot=0, dtype=dtypes.u8, name="args")
134 Ops.BITCAST dtypes.u64 [133] dtypes.u64
135 Ops.INDEX dtypes.u64 [134, 6]
136 Ops.LOAD dtypes.u64 [135]
137 Ops.REFPARAM dtypes.f32 [1, 136] ParamArg(slot=0, dtype=dtypes.f32)
138 Ops.BITCAST dtypes.i32 [133] dtypes.i32
139 Ops.INDEX dtypes.i32 [138, 33]
140 Ops.LOAD dtypes.i32 [139]
141 Ops.INDEX dtypes.i32 [138, 64]
142 Ops.LOAD dtypes.i32 [141]
143 Ops.SUB dtypes.i32 [142, 140]
144 Ops.RANGE dtypes.i32 [143] (AxisType.WEAK, 0)
145 Ops.ADD dtypes.i32 [140, 144]
146 Ops.INDEX dtypes.f32 [137, 145]
147 Ops.INDEX dtypes.u64 [134, 42]
148 Ops.LOAD dtypes.u64 [147]
149 Ops.REFPARAM dtypes.f32 [1, 148] ParamArg(slot=1, dtype=dtypes.f32)
150 Ops.INDEX dtypes.f32 [149, 145]
151 Ops.LOAD dtypes.f32 [150]
152 Ops.CONST dtypes.weakfloat [] 2.0
153 Ops.CAST dtypes.f32 [152] dtypes.f32
154 Ops.MUL dtypes.f32 [151, 153]
155 Ops.STORE dtypes.void [146, 154]
156 Ops.END dtypes.void [155, 144]
157 Ops.SINK dtypes.void [156] KernelInfo(name="E_15", estimates=Estimates(ops=15, lds=120, mem=120), optimized=True, split=(15, 2, 3))
158 Ops.LINEAR dtypes.void [132, 133, 134, 5, 6, 135, 136, 138, 32, 33, 139, 140, 63, 64, 141, 142, 41, 42, 147, 148, 1, 137, 143, 149, 152, 153, 144, 145, 150, 151, 146, 154, 155, 156, 157]
159 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_15(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4*2.0f);\n  }\n}\n"
160 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_15(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4*2.0f);\n  }\n}\n"
161 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
162 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 15), name="block_lo", addrspace=AddrSpace.ALU)
163 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 15), name="block_hi", addrspace=AddrSpace.ALU)
164 Ops.PROGRAM dtypes.void [157, 158, 159, 160] ProgramInfo(global_size=(15, 1, 1), params=(%118, %161, %162, %163), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
165 Ops.EXTERN dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
166 Ops.CALL dtypes.void [164, 165, 127] CallInfo()
167 Ops.LINEAR dtypes.void [131, 166]

