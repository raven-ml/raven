# tolk D151 golden=36b6e6055b28655b74549b13ffeb3b67
0 Ops.CONST dtypes.weakint [] 256
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 200
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.RANGE dtypes.i32 [3] (AxisType.LOOP, 0)
5 Ops.INDEX dtypes.f32 [1, 4]
6 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
7 Ops.INDEX dtypes.f32 [6, 4]
8 Ops.LOAD dtypes.f32 [7]
9 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
10 Ops.INDEX dtypes.f32 [9, 4]
11 Ops.LOAD dtypes.f32 [10]
12 Ops.ADD dtypes.f32 [8, 11]
13 Ops.STORE dtypes.void [5, 12]
14 Ops.END dtypes.void [13, 4]
15 Ops.SINK dtypes.void [14] KernelInfo(name="gated_store", optimized=True)
16 Ops.CONST dtypes.weakint [] 24
17 Ops.PARAM dtypes.u8 [16] ParamArg(slot=0, dtype=dtypes.u8, name="args")
18 Ops.BITCAST dtypes.u64 [17] dtypes.u64
19 Ops.CONST dtypes.weakint [] 2
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.INDEX dtypes.u64 [18, 20]
22 Ops.LOAD dtypes.u64 [21]
23 Ops.REFPARAM dtypes.f32 [0, 22] ParamArg(slot=2, dtype=dtypes.f32)
24 Ops.INDEX dtypes.f32 [23, 4]
25 Ops.CONST dtypes.weakint [] 0
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.INDEX dtypes.u64 [18, 26]
28 Ops.LOAD dtypes.u64 [27]
29 Ops.REFPARAM dtypes.f32 [0, 28] ParamArg(slot=0, dtype=dtypes.f32)
30 Ops.INDEX dtypes.f32 [29, 4]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.CONST dtypes.weakint [] 1
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.INDEX dtypes.u64 [18, 33]
35 Ops.LOAD dtypes.u64 [34]
36 Ops.REFPARAM dtypes.f32 [0, 35] ParamArg(slot=1, dtype=dtypes.f32)
37 Ops.INDEX dtypes.f32 [36, 4]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.ADD dtypes.f32 [31, 38]
40 Ops.STORE dtypes.void [24, 39]
41 Ops.END dtypes.void [40, 4]
42 Ops.SINK dtypes.void [41] KernelInfo(name="gated_store", estimates=Estimates(ops=200, lds=2400, mem=2400), optimized=True)
43 Ops.LINEAR dtypes.void [16, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 32, 33, 34, 35, 0, 23, 2, 3, 29, 36, 4, 30, 31, 37, 38, 24, 39, 40, 41, 42]
44 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void gated_store(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+2));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val2 = (*(((unsigned long*)(args_24))+1));\n  for (int Lidx0 = 0; Lidx0 < 200; Lidx0++) {\n    float val3 = (*(((float*)(val1))+Lidx0));\n    float val4 = (*(((float*)(val2))+Lidx0));\n    *(((float*)(val0))+Lidx0) = (val3+val4);\n  }\n}\n"
45 Ops.PROGRAM dtypes.void [42, 43, 44] ProgramInfo(params=(%6, %9, %1), globals=(0, 1, 2), outs=(2,), ins=(0, 1), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
46 Ops.SINK dtypes.void [15, 45]

