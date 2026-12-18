# tolk D151 golden=fd9b4c60b41f22d8a6f590434a2adaf0
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.u8 [0] ParamArg(slot=0, dtype=dtypes.u8)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CAST dtypes.i32 [0] dtypes.i32
5 Ops.SHRINK dtypes.u8 [1, 3, 4]
6 Ops.CAST dtypes.u8 [2] dtypes.u8
7 Ops.CONST dtypes.weakint [] 1
8 Ops.CAST dtypes.u8 [7] dtypes.u8
9 Ops.STACK dtypes.u8 [6, 8, 8, 6]
10 Ops.STORE dtypes.void [5, 9]
11 Ops.SINK dtypes.void [10, 10, 10, 10] KernelInfo(name="E", optimized=True)
12 Ops.CONST dtypes.weakint [] 8
13 Ops.PARAM dtypes.u8 [12] ParamArg(slot=0, dtype=dtypes.u8, name="args")
14 Ops.BITCAST dtypes.u64 [13] dtypes.u64
15 Ops.INDEX dtypes.u64 [14, 3]
16 Ops.LOAD dtypes.u64 [15]
17 Ops.REFPARAM dtypes.u8 [0, 16] ParamArg(slot=0, dtype=dtypes.u8)
18 Ops.SHRINK dtypes.u8 [17, 3, 4]
19 Ops.STORE dtypes.void [18, 9]
20 Ops.SINK dtypes.void [19, 19, 19, 19] KernelInfo(name="E", estimates=Estimates(lds=4, mem=4), optimized=True)
21 Ops.LINEAR dtypes.void [12, 13, 14, 2, 3, 15, 16, 0, 17, 4, 18, 6, 7, 8, 9, 19, 20]
22 Ops.SOURCE dtypes.void [] "typedef unsigned char unsigned_char4 __attribute__((aligned(1),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E(unsigned char* restrict args_8) {\n  unsigned long val0 = (*(((unsigned long*)(args_8))+0));\n  *((unsigned_char4*)((((unsigned char*)(val0))+0))) = (unsigned_char4){((unsigned char)(0u)),((unsigned char)(1u)),((unsigned char)(1u)),((unsigned char)(0u))};\n}\n"
23 Ops.PROGRAM dtypes.void [20, 21, 22] ProgramInfo(params=(%1,), globals=(0,), outs=(0,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
24 Ops.SINK dtypes.void [11, 23]

