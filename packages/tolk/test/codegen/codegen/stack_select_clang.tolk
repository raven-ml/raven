# tolk D80 D151 D527 golden=0ac5e600e92094cf8a0bd39b1f3b51e2
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 60
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 15), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 15), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 2
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 4
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.SHRINK dtypes.f32 [2, 10, 12]
14 Ops.CONST dtypes.weakint [] 28
15 Ops.PARAM dtypes.f32 [14] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.CONST dtypes.weakint [] -12
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.ADD dtypes.i32 [10, 17]
19 Ops.SHRINK dtypes.f32 [15, 18, 12]
20 Ops.CONST dtypes.weakfloat [] 0.0
21 Ops.CAST dtypes.f32 [20] dtypes.f32
22 Ops.STACK dtypes.f32 [21, 21, 21, 21]
23 Ops.CMPLT dtypes.bool [9, 7]
24 Ops.CONST dtypes.weakint [] 10
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.CMPLT dtypes.bool [7, 25]
27 Ops.AND dtypes.bool [23, 26]
28 Ops.LOAD dtypes.f32 [19, 22, 27]
29 Ops.STORE dtypes.void [13, 28]
30 Ops.AFTER dtypes.void [0, 29]
31 Ops.END dtypes.void [30, 6]
32 Ops.SINK dtypes.void [31] KernelInfo(name="E_15_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), optimized=True, split=(15, 2, 3))
33 Ops.CONST dtypes.weakint [] 32
34 Ops.PARAM dtypes.u8 [33] ParamArg(slot=0, dtype=dtypes.u8, name="args")
35 Ops.BITCAST dtypes.u64 [34] dtypes.u64
36 Ops.CONST dtypes.weakint [] 0
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.INDEX dtypes.u64 [35, 37]
39 Ops.LOAD dtypes.u64 [38]
40 Ops.REFPARAM dtypes.f32 [1, 39] ParamArg(slot=0, dtype=dtypes.f32)
41 Ops.BITCAST dtypes.i32 [34] dtypes.i32
42 Ops.INDEX dtypes.i32 [41, 12]
43 Ops.LOAD dtypes.i32 [42]
44 Ops.CONST dtypes.weakint [] 5
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.INDEX dtypes.i32 [41, 45]
47 Ops.LOAD dtypes.i32 [46]
48 Ops.SUB dtypes.i32 [47, 43]
49 Ops.RANGE dtypes.i32 [48] (AxisType.WEAK, 0)
50 Ops.ADD dtypes.i32 [43, 49]
51 Ops.SHL dtypes.i32 [50, 9]
52 Ops.SHRINK dtypes.f32 [40, 51, 12]
53 Ops.CONST dtypes.weakint [] 1
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.INDEX dtypes.u64 [35, 54]
56 Ops.LOAD dtypes.u64 [55]
57 Ops.REFPARAM dtypes.f32 [14, 56] ParamArg(slot=1, dtype=dtypes.f32)
58 Ops.ADD dtypes.i32 [51, 17]
59 Ops.SHRINK dtypes.f32 [57, 58, 12]
60 Ops.CMPLT dtypes.bool [9, 50]
61 Ops.CMPLT dtypes.bool [50, 25]
62 Ops.AND dtypes.bool [60, 61]
63 Ops.LOAD dtypes.f32 [59, 22, 62]
64 Ops.STORE dtypes.void [52, 63]
65 Ops.AFTER dtypes.void [0, 64]
66 Ops.END dtypes.void [65, 49]
67 Ops.SINK dtypes.void [66] KernelInfo(name="E_15_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), estimates=Estimates(ops=45, lds=480, mem=352), optimized=True, split=(15, 2, 3))
68 Ops.LINEAR dtypes.void [33, 34, 35, 36, 37, 38, 39, 41, 11, 12, 42, 43, 44, 45, 46, 47, 53, 54, 55, 56, 0, 1, 40, 48, 8, 9, 14, 57, 16, 17, 20, 21, 22, 24, 25, 49, 50, 51, 58, 59, 60, 61, 62, 63, 52, 64, 65, 66, 67]
69 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_15_4(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int alu1 = (alu0<<2);\n    float4 val4 = (((2<alu0)&(alu0<10))?*((float4*)((((float*)(val3))+(alu1+-12)))):(float4){0.0f,0.0f,0.0f,0.0f});\n    *((float4*)((((float*)(val0))+alu1))) = val4;\n  }\n}\n"
70 Ops.PROGRAM dtypes.void [67, 68, 69] ProgramInfo(global_size=(15, 1, 1), params=(%2, %15, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
71 Ops.SINK dtypes.void [32, 70]

