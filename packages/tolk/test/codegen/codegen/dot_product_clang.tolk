# tolk D25 D151 golden=bfe3281aa217d669796720d69fc41617
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 32
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.AFTER dtypes.f32 [5, 9, 12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.CONST dtypes.weakint [] 128
17 Ops.PARAM dtypes.f32 [16] ParamArg(slot=0, dtype=dtypes.f32)
18 Ops.CONST dtypes.weakint [] 2
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.SHL dtypes.i32 [12, 19]
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.SHRINK dtypes.f32 [17, 20, 22]
24 Ops.LOAD dtypes.f32 [23]
25 Ops.CONST dtypes.weakint [] 3
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.INDEX dtypes.f32 [24, 26]
28 Ops.PARAM dtypes.f32 [16] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.SHRINK dtypes.f32 [28, 20, 22]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.INDEX dtypes.f32 [30, 26]
32 Ops.INDEX dtypes.f32 [24, 19]
33 Ops.INDEX dtypes.f32 [30, 19]
34 Ops.CAST dtypes.i32 [0] dtypes.i32
35 Ops.INDEX dtypes.f32 [24, 34]
36 Ops.INDEX dtypes.f32 [30, 34]
37 Ops.INDEX dtypes.f32 [24, 3]
38 Ops.INDEX dtypes.f32 [30, 3]
39 Ops.MUL dtypes.f32 [37, 38]
40 Ops.MULACC dtypes.f32 [35, 36, 39]
41 Ops.MULACC dtypes.f32 [32, 33, 40]
42 Ops.MULACC dtypes.f32 [27, 31, 41]
43 Ops.ADD dtypes.f32 [15, 42]
44 Ops.STORE dtypes.void [14, 43]
45 Ops.END dtypes.void [44, 12]
46 Ops.AFTER dtypes.f32 [5, 45]
47 Ops.INDEX dtypes.f32 [46, 3]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.STORE dtypes.void [4, 48]
50 Ops.SINK dtypes.void [49] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), optimized=True)
51 Ops.CONST dtypes.weakint [] 24
52 Ops.PARAM dtypes.u8 [51] ParamArg(slot=0, dtype=dtypes.u8, name="args")
53 Ops.BITCAST dtypes.u64 [52] dtypes.u64
54 Ops.INDEX dtypes.u64 [53, 19]
55 Ops.LOAD dtypes.u64 [54]
56 Ops.REFPARAM dtypes.f32 [0, 55] ParamArg(slot=2, dtype=dtypes.f32)
57 Ops.INDEX dtypes.f32 [56, 3]
58 Ops.INDEX dtypes.u64 [53, 3]
59 Ops.LOAD dtypes.u64 [58]
60 Ops.REFPARAM dtypes.f32 [16, 59] ParamArg(slot=0, dtype=dtypes.f32)
61 Ops.SHRINK dtypes.f32 [60, 20, 22]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.INDEX dtypes.f32 [62, 26]
64 Ops.INDEX dtypes.u64 [53, 34]
65 Ops.LOAD dtypes.u64 [64]
66 Ops.REFPARAM dtypes.f32 [16, 65] ParamArg(slot=1, dtype=dtypes.f32)
67 Ops.SHRINK dtypes.f32 [66, 20, 22]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.INDEX dtypes.f32 [68, 26]
70 Ops.INDEX dtypes.f32 [62, 19]
71 Ops.INDEX dtypes.f32 [68, 19]
72 Ops.INDEX dtypes.f32 [62, 34]
73 Ops.INDEX dtypes.f32 [68, 34]
74 Ops.INDEX dtypes.f32 [62, 3]
75 Ops.INDEX dtypes.f32 [68, 3]
76 Ops.MUL dtypes.f32 [74, 75]
77 Ops.MULACC dtypes.f32 [72, 73, 76]
78 Ops.MULACC dtypes.f32 [70, 71, 77]
79 Ops.MULACC dtypes.f32 [63, 69, 78]
80 Ops.ADD dtypes.f32 [15, 79]
81 Ops.STORE dtypes.void [14, 80]
82 Ops.END dtypes.void [81, 12]
83 Ops.AFTER dtypes.f32 [5, 82]
84 Ops.INDEX dtypes.f32 [83, 3]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.STORE dtypes.void [57, 85]
87 Ops.SINK dtypes.void [86] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), estimates=Estimates(ops=256, lds=1028, mem=1028), optimized=True)
88 Ops.LINEAR dtypes.void [51, 52, 0, 5, 53, 2, 3, 58, 59, 34, 64, 65, 18, 19, 6, 7, 8, 10, 11, 16, 60, 21, 22, 25, 26, 66, 9, 12, 13, 14, 15, 20, 61, 62, 67, 68, 63, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 54, 55, 83, 84, 85, 56, 57, 86, 87]
89 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void dot_product(unsigned char* restrict args_24) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  *(buf0+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 32; Lidx0++) {\n    int alu1 = (Lidx0<<2);\n    float4 val2 = (*((float4*)((((float*)(val0))+alu1))));\n    float4 val3 = (*((float4*)((((float*)(val1))+alu1))));\n    *(buf0+0) = ((*(buf0+0))+__builtin_fmaf(val2[3],val3[3],__builtin_fmaf(val2[2],val3[2],__builtin_fmaf(val2[1],val3[1],(val2[0]*val3[0])))));\n  }\n  unsigned long val4 = (*(((unsigned long*)(args_24))+2));\n  *(((float*)(val4))+0) = (*(buf0+0));\n}\n"
90 Ops.PROGRAM dtypes.void [87, 88, 89] ProgramInfo(params=(%17, %28, %1), globals=(0, 1, 2), outs=(2,), ins=(0, 1), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
91 Ops.SINK dtypes.void [50, 90]

