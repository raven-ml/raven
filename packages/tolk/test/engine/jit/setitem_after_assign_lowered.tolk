# tolk D80 D141 D151 golden=158c795164ab1b110237deda1ed2e385
0 Ops.CONST dtypes.weakint [] 3
1 Ops.CONST dtypes.weakint [] 24
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.BITCAST dtypes.i32 [2] dtypes.i32
10 Ops.CONST dtypes.weakint [] 2
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CAST dtypes.i32 [0] dtypes.i32
15 Ops.INDEX dtypes.i32 [9, 14]
16 Ops.LOAD dtypes.i32 [15]
17 Ops.SUB dtypes.i32 [16, 13]
18 Ops.RANGE dtypes.i32 [17] (AxisType.WEAK, 0)
19 Ops.ADD dtypes.i32 [13, 18]
20 Ops.INDEX dtypes.f32 [8, 19]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.CONST dtypes.weakfloat [] 1.0
23 Ops.CAST dtypes.f32 [22] dtypes.f32
24 Ops.ADD dtypes.f32 [21, 23]
25 Ops.STORE dtypes.void [20, 24]
26 Ops.END dtypes.void [25, 18]
27 Ops.SINK dtypes.void [26] KernelInfo(name="E_3", estimates=Estimates(ops=3, lds=24, mem=24), optimized=True, split=(3, 1, 2))
28 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 0, 14, 15, 16, 8, 17, 22, 23, 18, 19, 20, 21, 24, 25, 26, 27]
29 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_3(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  int val1 = (*(((int*)(args_24))+2));\n  int val2 = (*(((int*)(args_24))+3));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    float val3 = (*(((float*)(val0))+(val1+Lidx0)));\n    *(((float*)(val0))+(val1+Lidx0)) = (val3+1.0f);\n  }\n}\n"
30 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_3(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  int val1 = (*(((int*)(args_24))+2));\n  int val2 = (*(((int*)(args_24))+3));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    float val3 = (*(((float*)(val0))+(val1+Lidx0)));\n    *(((float*)(val0))+(val1+Lidx0)) = (val3+1.0f);\n  }\n}\n"
31 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
32 Ops.STACK dtypes.void []
33 Ops.PARAM dtypes.i32 [32] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(0, 3), name="block_lo", addrspace=AddrSpace.ALU)
34 Ops.PARAM dtypes.i32 [32] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 3), name="block_hi", addrspace=AddrSpace.ALU)
35 Ops.PROGRAM dtypes.void [27, 28, 29, 30] ProgramInfo(global_size=(3, 1, 1), params=(%31, %33, %34), globals=(0,), outs=(0,), ins=(0,), target=Target(device="CPU", arch="x86_64,x86-64"))
36 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
37 Ops.CALL dtypes.void [35, 36] CallInfo()
38 Ops.CONST dtypes.weakint [] 8
39 Ops.PARAM dtypes.u8 [38] ParamArg(slot=0, dtype=dtypes.u8, name="args")
40 Ops.BITCAST dtypes.u64 [39] dtypes.u64
41 Ops.INDEX dtypes.u64 [40, 5]
42 Ops.LOAD dtypes.u64 [41]
43 Ops.REFPARAM dtypes.f32 [0, 42] ParamArg(slot=0, dtype=dtypes.f32)
44 Ops.INDEX dtypes.f32 [43, 5]
45 Ops.CONST dtypes.weakfloat [] 5.0
46 Ops.CAST dtypes.f32 [45] dtypes.f32
47 Ops.STORE dtypes.void [44, 46]
48 Ops.SINK dtypes.void [47] KernelInfo(name="E", estimates=Estimates(lds=4, mem=4), optimized=True)
49 Ops.LINEAR dtypes.void [38, 39, 40, 4, 5, 41, 42, 0, 43, 44, 45, 46, 47, 48]
50 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E(unsigned char* restrict args_8) {\n  unsigned long val0 = (*(((unsigned long*)(args_8))+0));\n  *(((float*)(val0))+0) = 5.0f;\n}\n"
51 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E(unsigned char* restrict args_8) {\n  unsigned long val0 = (*(((unsigned long*)(args_8))+0));\n  *(((float*)(val0))+0) = 5.0f;\n}\n"
52 Ops.PROGRAM dtypes.void [48, 49, 50, 51] ProgramInfo(params=(%31,), globals=(0,), outs=(0,), target=Target(device="CPU", arch="x86_64,x86-64"))
53 Ops.CALL dtypes.void [52, 36] CallInfo()
54 Ops.LINEAR dtypes.void [37, 53]

