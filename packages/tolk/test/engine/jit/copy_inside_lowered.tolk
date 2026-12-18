# tolk D141 D151 golden=36f6a5924fb679540763da3f9d784eeb
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
3 Ops.STORE dtypes.void [1, 2]
4 Ops.CONST dtypes.weakint [] 256
5 Ops.ALLOC dtypes.i8 [4] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU:1")
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CONST dtypes.weakint [] 64
8 Ops.SHRINK dtypes.i8 [5, 6, 7]
9 Ops.BITCAST dtypes.f32 [8] dtypes.f32
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
11 Ops.CALL dtypes.void [3, 9, 10] CallInfo()
12 Ops.CONST dtypes.weakint [] 24
13 Ops.PARAM dtypes.u8 [12] ParamArg(slot=0, dtype=dtypes.u8, name="args")
14 Ops.BITCAST dtypes.u64 [13] dtypes.u64
15 Ops.CAST dtypes.i32 [6] dtypes.i32
16 Ops.INDEX dtypes.u64 [14, 15]
17 Ops.LOAD dtypes.u64 [16]
18 Ops.REFPARAM dtypes.f32 [0, 17] ParamArg(slot=0, dtype=dtypes.f32)
19 Ops.CONST dtypes.weakint [] 4
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.SHRINK dtypes.f32 [18, 15, 20]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.INDEX dtypes.u64 [14, 23]
25 Ops.LOAD dtypes.u64 [24]
26 Ops.REFPARAM dtypes.f32 [0, 25] ParamArg(slot=1, dtype=dtypes.f32)
27 Ops.SHRINK dtypes.f32 [26, 15, 20]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.INDEX dtypes.f32 [28, 15]
30 Ops.INDEX dtypes.f32 [28, 23]
31 Ops.CONST dtypes.weakint [] 2
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.INDEX dtypes.f32 [28, 32]
34 Ops.CONST dtypes.weakint [] 3
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.INDEX dtypes.f32 [28, 35]
37 Ops.SHRINK dtypes.f32 [26, 20, 20]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.INDEX dtypes.f32 [38, 15]
40 Ops.INDEX dtypes.f32 [38, 23]
41 Ops.INDEX dtypes.f32 [38, 32]
42 Ops.INDEX dtypes.f32 [38, 35]
43 Ops.CONST dtypes.weakint [] 8
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.SHRINK dtypes.f32 [26, 44, 20]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.INDEX dtypes.f32 [46, 15]
48 Ops.INDEX dtypes.f32 [46, 23]
49 Ops.INDEX dtypes.f32 [46, 32]
50 Ops.INDEX dtypes.f32 [46, 35]
51 Ops.CONST dtypes.weakint [] 12
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.SHRINK dtypes.f32 [26, 52, 20]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.INDEX dtypes.f32 [54, 15]
56 Ops.INDEX dtypes.f32 [54, 23]
57 Ops.INDEX dtypes.f32 [54, 32]
58 Ops.INDEX dtypes.f32 [54, 35]
59 Ops.STACK dtypes.f32 [29, 30, 33, 36, 39, 40, 41, 42, 47, 48, 49, 50, 55, 56, 57, 58]
60 Ops.INDEX dtypes.u64 [14, 32]
61 Ops.LOAD dtypes.u64 [60]
62 Ops.REFPARAM dtypes.f32 [0, 61] ParamArg(slot=2, dtype=dtypes.f32)
63 Ops.SHRINK dtypes.f32 [62, 15, 20]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.INDEX dtypes.f32 [64, 15]
66 Ops.INDEX dtypes.f32 [64, 23]
67 Ops.INDEX dtypes.f32 [64, 32]
68 Ops.INDEX dtypes.f32 [64, 35]
69 Ops.SHRINK dtypes.f32 [62, 20, 20]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.INDEX dtypes.f32 [70, 15]
72 Ops.INDEX dtypes.f32 [70, 23]
73 Ops.INDEX dtypes.f32 [70, 32]
74 Ops.INDEX dtypes.f32 [70, 35]
75 Ops.SHRINK dtypes.f32 [62, 44, 20]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.INDEX dtypes.f32 [76, 15]
78 Ops.INDEX dtypes.f32 [76, 23]
79 Ops.INDEX dtypes.f32 [76, 32]
80 Ops.INDEX dtypes.f32 [76, 35]
81 Ops.SHRINK dtypes.f32 [62, 52, 20]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.INDEX dtypes.f32 [82, 15]
84 Ops.INDEX dtypes.f32 [82, 23]
85 Ops.INDEX dtypes.f32 [82, 32]
86 Ops.INDEX dtypes.f32 [82, 35]
87 Ops.STACK dtypes.f32 [65, 66, 67, 68, 71, 72, 73, 74, 77, 78, 79, 80, 83, 84, 85, 86]
88 Ops.ADD dtypes.f32 [59, 87]
89 Ops.INDEX dtypes.f32 [88, 15]
90 Ops.INDEX dtypes.f32 [88, 23]
91 Ops.INDEX dtypes.f32 [88, 32]
92 Ops.INDEX dtypes.f32 [88, 35]
93 Ops.STACK dtypes.f32 [89, 90, 91, 92]
94 Ops.STORE dtypes.void [21, 93]
95 Ops.SHRINK dtypes.f32 [18, 20, 20]
96 Ops.INDEX dtypes.f32 [88, 20]
97 Ops.CONST dtypes.weakint [] 5
98 Ops.CAST dtypes.i32 [97] dtypes.i32
99 Ops.INDEX dtypes.f32 [88, 98]
100 Ops.CONST dtypes.weakint [] 6
101 Ops.CAST dtypes.i32 [100] dtypes.i32
102 Ops.INDEX dtypes.f32 [88, 101]
103 Ops.CONST dtypes.weakint [] 7
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.INDEX dtypes.f32 [88, 104]
106 Ops.STACK dtypes.f32 [96, 99, 102, 105]
107 Ops.STORE dtypes.void [95, 106]
108 Ops.SHRINK dtypes.f32 [18, 44, 20]
109 Ops.INDEX dtypes.f32 [88, 44]
110 Ops.CONST dtypes.weakint [] 9
111 Ops.CAST dtypes.i32 [110] dtypes.i32
112 Ops.INDEX dtypes.f32 [88, 111]
113 Ops.CONST dtypes.weakint [] 10
114 Ops.CAST dtypes.i32 [113] dtypes.i32
115 Ops.INDEX dtypes.f32 [88, 114]
116 Ops.CONST dtypes.weakint [] 11
117 Ops.CAST dtypes.i32 [116] dtypes.i32
118 Ops.INDEX dtypes.f32 [88, 117]
119 Ops.STACK dtypes.f32 [109, 112, 115, 118]
120 Ops.STORE dtypes.void [108, 119]
121 Ops.SHRINK dtypes.f32 [18, 52, 20]
122 Ops.INDEX dtypes.f32 [88, 52]
123 Ops.CONST dtypes.weakint [] 13
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.INDEX dtypes.f32 [88, 124]
126 Ops.CONST dtypes.weakint [] 14
127 Ops.CAST dtypes.i32 [126] dtypes.i32
128 Ops.INDEX dtypes.f32 [88, 127]
129 Ops.CONST dtypes.weakint [] 15
130 Ops.CAST dtypes.i32 [129] dtypes.i32
131 Ops.INDEX dtypes.f32 [88, 130]
132 Ops.STACK dtypes.f32 [122, 125, 128, 131]
133 Ops.STORE dtypes.void [121, 132]
134 Ops.SINK dtypes.void [94, 94, 94, 94, 107, 107, 107, 107, 120, 120, 120, 120, 133, 133, 133, 133] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=16, lds=192, mem=192), optimized=True)
135 Ops.LINEAR dtypes.void [12, 13, 14, 6, 15, 16, 17, 22, 23, 24, 25, 0, 19, 20, 26, 27, 28, 37, 38, 43, 44, 45, 46, 51, 52, 53, 54, 31, 32, 60, 61, 62, 63, 64, 69, 70, 75, 76, 81, 82, 18, 21, 29, 30, 33, 34, 35, 36, 39, 40, 41, 42, 47, 48, 49, 50, 55, 56, 57, 58, 59, 65, 66, 67, 68, 71, 72, 73, 74, 77, 78, 79, 80, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 94, 107, 120, 133, 134]
136 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_24))+2));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}+(float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]});\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
137 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_24))+2));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}+(float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]});\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu0, alu0, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu0, alu0, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu0, alu0, 12, 13, 14, 15));\n}\n"
138 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
139 Ops.PROGRAM dtypes.void [134, 135, 136, 137] ProgramInfo(params=(%1, %2, %138), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
140 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU:1")
141 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU:1")
142 Ops.CALL dtypes.void [139, 140, 9, 141] CallInfo()
143 Ops.LINEAR dtypes.void [11, 142]

