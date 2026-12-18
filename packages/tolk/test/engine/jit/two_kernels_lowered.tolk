# tolk D141 D151 golden=96c135013f1046c37fdbd8de7bfe9840
0 Ops.CONST dtypes.weakint [] 1
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.INDEX dtypes.f32 [8, 5]
10 Ops.CAST dtypes.i32 [0] dtypes.i32
11 Ops.INDEX dtypes.u64 [3, 10]
12 Ops.LOAD dtypes.u64 [11]
13 Ops.REFPARAM dtypes.f32 [0, 12] ParamArg(slot=1, dtype=dtypes.f32)
14 Ops.INDEX dtypes.f32 [13, 5]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.CONST dtypes.weakfloat [] 1.0
17 Ops.CAST dtypes.f32 [16] dtypes.f32
18 Ops.ADD dtypes.f32 [15, 17]
19 Ops.STORE dtypes.void [9, 18]
20 Ops.SINK dtypes.void [19] KernelInfo(name="E", estimates=Estimates(ops=1, lds=8, mem=8), optimized=True)
21 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 0, 10, 11, 12, 13, 14, 15, 8, 9, 16, 17, 18, 19, 20]
22 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float val2 = (*(((float*)(val1))+0));\n  *(((float*)(val0))+0) = (val2+1.0f);\n}\n"
23 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float val2 = (*(((float*)(val1))+0));\n  *(((float*)(val0))+0) = (val2+1.0f);\n}\n"
24 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
25 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
26 Ops.PROGRAM dtypes.void [20, 21, 22, 23] ProgramInfo(params=(%24, %25), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
27 Ops.CONST dtypes.weakint [] 256
28 Ops.ALLOC dtypes.i8 [27] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
29 Ops.CONST dtypes.weakint [] 4
30 Ops.SHRINK dtypes.i8 [28, 4, 29]
31 Ops.BITCAST dtypes.f32 [30] dtypes.f32
32 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
33 Ops.CALL dtypes.void [26, 31, 32] CallInfo()
34 Ops.CONST dtypes.weakfloat [] 2.0
35 Ops.CAST dtypes.f32 [34] dtypes.f32
36 Ops.MUL dtypes.f32 [15, 35]
37 Ops.STORE dtypes.void [9, 36]
38 Ops.SINK dtypes.void [37] KernelInfo(name="E", estimates=Estimates(ops=1, lds=8, mem=8), optimized=True)
39 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 0, 10, 11, 12, 13, 14, 15, 8, 9, 34, 35, 36, 37, 38]
40 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float val2 = (*(((float*)(val1))+0));\n  *(((float*)(val0))+0) = (val2*2.0f);\n}\n"
41 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float val2 = (*(((float*)(val1))+0));\n  *(((float*)(val0))+0) = (val2*2.0f);\n}\n"
42 Ops.PROGRAM dtypes.void [38, 39, 40, 41] ProgramInfo(params=(%24, %25), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
43 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
44 Ops.CALL dtypes.void [42, 43, 31] CallInfo()
45 Ops.LINEAR dtypes.void [33, 44]

