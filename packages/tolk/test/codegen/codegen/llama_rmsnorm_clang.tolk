# tolk D25 D80 D141 D151 golden=873a8adc9640505eb507e72ccbb7e614
0 Ops.CONST dtypes.weakint [] 2
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CAST dtypes.i32 [0] dtypes.i32
5 Ops.SHRINK dtypes.f32 [1, 3, 4]
6 Ops.CONST dtypes.weakfloat [] 1.0
7 Ops.CAST dtypes.f32 [6] dtypes.f32
8 Ops.CONST dtypes.weakint [] 16
9 Ops.PARAM dtypes.f32 [8] ParamArg(slot=1, dtype=dtypes.f32)
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SHRINK dtypes.f32 [9, 11, 11]
13 Ops.LOAD dtypes.f32 [12]
14 Ops.CONST dtypes.weakint [] 3
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.f32 [13, 15]
17 Ops.CONST dtypes.weakint [] 12
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.SHRINK dtypes.f32 [9, 18, 11]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.INDEX dtypes.f32 [20, 15]
22 Ops.STACK dtypes.f32 [16, 21]
23 Ops.INDEX dtypes.f32 [13, 4]
24 Ops.INDEX dtypes.f32 [20, 4]
25 Ops.STACK dtypes.f32 [23, 24]
26 Ops.CONST dtypes.weakint [] 1
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.INDEX dtypes.f32 [13, 27]
29 Ops.INDEX dtypes.f32 [20, 27]
30 Ops.STACK dtypes.f32 [28, 29]
31 Ops.INDEX dtypes.f32 [13, 3]
32 Ops.INDEX dtypes.f32 [20, 3]
33 Ops.STACK dtypes.f32 [31, 32]
34 Ops.SHRINK dtypes.f32 [9, 3, 11]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.INDEX dtypes.f32 [35, 15]
37 Ops.CONST dtypes.weakint [] 8
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.SHRINK dtypes.f32 [9, 38, 11]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.INDEX dtypes.f32 [40, 15]
42 Ops.STACK dtypes.f32 [36, 41]
43 Ops.INDEX dtypes.f32 [35, 4]
44 Ops.INDEX dtypes.f32 [40, 4]
45 Ops.STACK dtypes.f32 [43, 44]
46 Ops.INDEX dtypes.f32 [35, 27]
47 Ops.INDEX dtypes.f32 [40, 27]
48 Ops.STACK dtypes.f32 [46, 47]
49 Ops.INDEX dtypes.f32 [35, 3]
50 Ops.INDEX dtypes.f32 [40, 3]
51 Ops.STACK dtypes.f32 [49, 50]
52 Ops.MUL dtypes.f32 [51, 51]
53 Ops.MULACC dtypes.f32 [48, 48, 52]
54 Ops.MULACC dtypes.f32 [45, 45, 53]
55 Ops.MULACC dtypes.f32 [42, 42, 54]
56 Ops.MULACC dtypes.f32 [33, 33, 55]
57 Ops.MULACC dtypes.f32 [30, 30, 56]
58 Ops.MULACC dtypes.f32 [25, 25, 57]
59 Ops.MULACC dtypes.f32 [22, 22, 58]
60 Ops.CONST dtypes.weakfloat [] 0.125
61 Ops.CAST dtypes.f32 [60] dtypes.f32
62 Ops.MUL dtypes.f32 [59, 61]
63 Ops.CONST dtypes.weakfloat [] 9.999999747378752e-06
64 Ops.CAST dtypes.f32 [63] dtypes.f32
65 Ops.ADD dtypes.f32 [62, 64]
66 Ops.SQRT dtypes.f32 [65]
67 Ops.FDIV dtypes.f32 [7, 66]
68 Ops.STORE dtypes.void [5, 67]
69 Ops.SINK dtypes.void [68, 68] KernelInfo(name="r_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
70 Ops.PARAM dtypes.u8 [8] ParamArg(slot=0, dtype=dtypes.u8, name="args")
71 Ops.BITCAST dtypes.u64 [70] dtypes.u64
72 Ops.INDEX dtypes.u64 [71, 3]
73 Ops.LOAD dtypes.u64 [72]
74 Ops.REFPARAM dtypes.f32 [0, 73] ParamArg(slot=0, dtype=dtypes.f32)
75 Ops.SHRINK dtypes.f32 [74, 3, 4]
76 Ops.INDEX dtypes.u64 [71, 27]
77 Ops.LOAD dtypes.u64 [76]
78 Ops.REFPARAM dtypes.f32 [8, 77] ParamArg(slot=1, dtype=dtypes.f32)
79 Ops.SHRINK dtypes.f32 [78, 11, 11]
80 Ops.LOAD dtypes.f32 [79]
81 Ops.INDEX dtypes.f32 [80, 15]
82 Ops.SHRINK dtypes.f32 [78, 18, 11]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.INDEX dtypes.f32 [83, 15]
85 Ops.STACK dtypes.f32 [81, 84]
86 Ops.INDEX dtypes.f32 [80, 4]
87 Ops.INDEX dtypes.f32 [83, 4]
88 Ops.STACK dtypes.f32 [86, 87]
89 Ops.INDEX dtypes.f32 [80, 27]
90 Ops.INDEX dtypes.f32 [83, 27]
91 Ops.STACK dtypes.f32 [89, 90]
92 Ops.INDEX dtypes.f32 [80, 3]
93 Ops.INDEX dtypes.f32 [83, 3]
94 Ops.STACK dtypes.f32 [92, 93]
95 Ops.SHRINK dtypes.f32 [78, 3, 11]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.INDEX dtypes.f32 [96, 15]
98 Ops.SHRINK dtypes.f32 [78, 38, 11]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.INDEX dtypes.f32 [99, 15]
101 Ops.STACK dtypes.f32 [97, 100]
102 Ops.INDEX dtypes.f32 [96, 4]
103 Ops.INDEX dtypes.f32 [99, 4]
104 Ops.STACK dtypes.f32 [102, 103]
105 Ops.INDEX dtypes.f32 [96, 27]
106 Ops.INDEX dtypes.f32 [99, 27]
107 Ops.STACK dtypes.f32 [105, 106]
108 Ops.INDEX dtypes.f32 [96, 3]
109 Ops.INDEX dtypes.f32 [99, 3]
110 Ops.STACK dtypes.f32 [108, 109]
111 Ops.MUL dtypes.f32 [110, 110]
112 Ops.MULACC dtypes.f32 [107, 107, 111]
113 Ops.MULACC dtypes.f32 [104, 104, 112]
114 Ops.MULACC dtypes.f32 [101, 101, 113]
115 Ops.MULACC dtypes.f32 [94, 94, 114]
116 Ops.MULACC dtypes.f32 [91, 91, 115]
117 Ops.MULACC dtypes.f32 [88, 88, 116]
118 Ops.MULACC dtypes.f32 [85, 85, 117]
119 Ops.MUL dtypes.f32 [118, 61]
120 Ops.ADD dtypes.f32 [119, 64]
121 Ops.SQRT dtypes.f32 [120]
122 Ops.FDIV dtypes.f32 [7, 121]
123 Ops.STORE dtypes.void [75, 122]
124 Ops.SINK dtypes.void [123, 123] KernelInfo(name="r_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=38, lds=72, mem=72), optimized=True)
125 Ops.LINEAR dtypes.void [8, 70, 71, 2, 3, 72, 73, 26, 27, 76, 77, 78, 10, 11, 79, 80, 17, 18, 82, 83, 95, 96, 37, 38, 98, 99, 0, 74, 4, 75, 6, 7, 14, 15, 81, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 97, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 60, 61, 119, 63, 64, 120, 121, 122, 123, 124]
126 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n#if !__has_builtin(__builtin_elementwise_sqrt)\n#define __builtin_elementwise_sqrt tolk_lanes_sqrt\nstatic inline __attribute__((overloadable, always_inline)) float2 tolk_lanes_sqrt(float2 a) { return (float2){__builtin_sqrtf(a[0]), __builtin_sqrtf(a[1])}; }\n#endif\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float2 tolk_lanes_fma(float2 a, float2 b, float2 c) { return (float2){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_2_8(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+4))));\n  float4 val3 = (*((float4*)((((float*)(val1))+12))));\n  float4 val4 = (*((float4*)((((float*)(val1))+0))));\n  float4 val5 = (*((float4*)((((float*)(val1))+8))));\n  float2 cast0 = ((float2)__builtin_shufflevector(val2, val3, 3, 7));\n  float2 cast1 = ((float2)__builtin_shufflevector(val2, val3, 2, 6));\n  float2 cast2 = ((float2)__builtin_shufflevector(val2, val3, 1, 5));\n  float2 cast3 = ((float2)__builtin_shufflevector(val2, val3, 0, 4));\n  float2 cast4 = ((float2)__builtin_shufflevector(val4, val5, 3, 7));\n  float2 cast5 = ((float2)__builtin_shufflevector(val4, val5, 2, 6));\n  float2 cast6 = ((float2)__builtin_shufflevector(val4, val5, 1, 5));\n  float2 cast7 = ((float2)__builtin_shufflevector(val4, val5, 0, 4));\n  *((float2*)((((float*)(val0))+0))) = (1.0f/__builtin_elementwise_sqrt(((__builtin_elementwise_fma(cast0, cast0, __builtin_elementwise_fma(cast1, cast1, __builtin_elementwise_fma(cast2, cast2, __builtin_elementwise_fma(cast3, cast3, __builtin_elementwise_fma(cast4, cast4, __builtin_elementwise_fma(cast5, cast5, __builtin_elementwise_fma(cast6, cast6, (cast7*cast7))))))))*0.125f)+9.999999747378752e-06f)));\n}\n"
127 Ops.PROGRAM dtypes.void [124, 125, 126] ProgramInfo(params=(%1, %9), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
128 Ops.SINK dtypes.void [69, 127]

