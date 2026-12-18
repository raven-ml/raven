# tolk D151 golden=4a41fda237e984e2b7954e92d4b6e05d
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 2
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.AFTER dtypes.f32 [5, 9, 12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.PARAM dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 12]
18 Ops.LOAD dtypes.f32 [17]
19 Ops.ADD dtypes.f32 [15, 18]
20 Ops.STORE dtypes.void [14, 19]
21 Ops.END dtypes.void [20, 12]
22 Ops.AFTER dtypes.f32 [5, 21]
23 Ops.INDEX dtypes.f32 [22, 3]
24 Ops.LOAD dtypes.f32 [23]
25 Ops.CONST dtypes.weakfloat [] 6.0
26 Ops.CAST dtypes.f32 [25] dtypes.f32
27 Ops.MUL dtypes.f32 [24, 26]
28 Ops.STORE dtypes.void [4, 27]
29 Ops.SINK dtypes.void [28] KernelInfo(name="r_2", optimized=True)
30 Ops.CONST dtypes.weakint [] 16
31 Ops.PARAM dtypes.u8 [30] ParamArg(slot=0, dtype=dtypes.u8, name="args")
32 Ops.BITCAST dtypes.u64 [31] dtypes.u64
33 Ops.INDEX dtypes.u64 [32, 3]
34 Ops.LOAD dtypes.u64 [33]
35 Ops.REFPARAM dtypes.f32 [0, 34] ParamArg(slot=0, dtype=dtypes.f32)
36 Ops.INDEX dtypes.f32 [35, 3]
37 Ops.CAST dtypes.i32 [0] dtypes.i32
38 Ops.INDEX dtypes.u64 [32, 37]
39 Ops.LOAD dtypes.u64 [38]
40 Ops.REFPARAM dtypes.f32 [10, 39] ParamArg(slot=1, dtype=dtypes.f32)
41 Ops.INDEX dtypes.f32 [40, 12]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.ADD dtypes.f32 [15, 42]
44 Ops.STORE dtypes.void [14, 43]
45 Ops.END dtypes.void [44, 12]
46 Ops.AFTER dtypes.f32 [5, 45]
47 Ops.INDEX dtypes.f32 [46, 3]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.MUL dtypes.f32 [48, 26]
50 Ops.STORE dtypes.void [36, 49]
51 Ops.SINK dtypes.void [50] KernelInfo(name="r_2", estimates=Estimates(ops=3, lds=12, mem=12), optimized=True)
52 Ops.LINEAR dtypes.void [30, 31, 0, 5, 32, 37, 38, 39, 2, 3, 6, 7, 8, 10, 11, 40, 9, 12, 13, 14, 15, 41, 42, 43, 44, 45, 33, 34, 46, 47, 48, 35, 36, 25, 26, 49, 50, 51]
53 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_2(unsigned char* restrict args_16) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_16))+1));\n  *(buf0+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {\n    float val1 = (*(((float*)(val0))+Lidx0));\n    *(buf0+0) = ((*(buf0+0))+val1);\n  }\n  unsigned long val2 = (*(((unsigned long*)(args_16))+0));\n  *(((float*)(val2))+0) = ((*(buf0+0))*6.0f);\n}\n"
54 Ops.PROGRAM dtypes.void [51, 52, 53] ProgramInfo(params=(%1, %16), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
55 Ops.SINK dtypes.void [29, 54]

