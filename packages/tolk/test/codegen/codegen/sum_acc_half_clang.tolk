# tolk D151 golden=d51d38b69cbcc58977e90ea6264f464f
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f16 [0] ParamArg(slot=0, dtype=dtypes.f16)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f16 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 3
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.AFTER dtypes.f32 [5, 9, 12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.PARAM dtypes.f16 [10] ParamArg(slot=1, dtype=dtypes.f16)
17 Ops.INDEX dtypes.f16 [16, 12]
18 Ops.LOAD dtypes.f16 [17]
19 Ops.CAST dtypes.f32 [18] dtypes.f32
20 Ops.ADD dtypes.f32 [15, 19]
21 Ops.STORE dtypes.void [14, 20]
22 Ops.END dtypes.void [21, 12]
23 Ops.AFTER dtypes.f32 [5, 22]
24 Ops.INDEX dtypes.f32 [23, 3]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.CAST dtypes.f16 [25] dtypes.f16
27 Ops.STORE dtypes.void [4, 26]
28 Ops.SINK dtypes.void [27] KernelInfo(name="r_3", optimized=True)
29 Ops.CONST dtypes.weakint [] 16
30 Ops.PARAM dtypes.u8 [29] ParamArg(slot=0, dtype=dtypes.u8, name="args")
31 Ops.BITCAST dtypes.u64 [30] dtypes.u64
32 Ops.INDEX dtypes.u64 [31, 3]
33 Ops.LOAD dtypes.u64 [32]
34 Ops.REFPARAM dtypes.f16 [0, 33] ParamArg(slot=0, dtype=dtypes.f16)
35 Ops.INDEX dtypes.f16 [34, 3]
36 Ops.CAST dtypes.i32 [0] dtypes.i32
37 Ops.INDEX dtypes.u64 [31, 36]
38 Ops.LOAD dtypes.u64 [37]
39 Ops.REFPARAM dtypes.f16 [10, 38] ParamArg(slot=1, dtype=dtypes.f16)
40 Ops.INDEX dtypes.f16 [39, 12]
41 Ops.LOAD dtypes.f16 [40]
42 Ops.CAST dtypes.f32 [41] dtypes.f32
43 Ops.ADD dtypes.f32 [15, 42]
44 Ops.STORE dtypes.void [14, 43]
45 Ops.END dtypes.void [44, 12]
46 Ops.AFTER dtypes.f32 [5, 45]
47 Ops.INDEX dtypes.f32 [46, 3]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.CAST dtypes.f16 [48] dtypes.f16
50 Ops.STORE dtypes.void [35, 49]
51 Ops.SINK dtypes.void [50] KernelInfo(name="r_3", estimates=Estimates(ops=3, lds=8, mem=8), optimized=True)
52 Ops.LINEAR dtypes.void [29, 30, 0, 5, 31, 36, 37, 38, 2, 3, 6, 7, 8, 10, 11, 39, 9, 12, 13, 14, 15, 40, 41, 42, 43, 44, 45, 32, 33, 46, 47, 48, 34, 35, 49, 50, 51]
53 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_3(unsigned char* restrict args_16) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_16))+1));\n  *(buf0+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    __fp16 val1 = (*(((__fp16*)(val0))+Lidx0));\n    *(buf0+0) = ((*(buf0+0))+((float)(val1)));\n  }\n  unsigned long val2 = (*(((unsigned long*)(args_16))+0));\n  *(((__fp16*)(val2))+0) = ((__fp16)((*(buf0+0))));\n}\n"
54 Ops.PROGRAM dtypes.void [51, 52, 53] ProgramInfo(params=(%1, %16), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
55 Ops.SINK dtypes.void [28, 54]

