# tolk D141 D151 D515 golden=d9b23911a76afccf8b918b096b1ddbf6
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
86 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
87 Ops.PARAM dtypes.f32 [29] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
88 Ops.CALL dtypes.void [85, 86, 87] CallInfo()
89 Ops.LINEAR dtypes.void [88]

