# tolk D151 golden=0de1235199dad66118d199b2b741f3a1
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
10 Ops.STACK dtypes.void []
11 Ops.PARAM dtypes.i32 [10] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 64), addrspace=AddrSpace.ALU)
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.AFTER dtypes.f32 [5, 9, 12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.CONST dtypes.weakint [] 64
17 Ops.PARAM dtypes.f32 [16] ParamArg(slot=1, dtype=dtypes.f32)
18 Ops.INDEX dtypes.f32 [17, 12]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.ADD dtypes.f32 [15, 19]
21 Ops.STORE dtypes.void [14, 20]
22 Ops.END dtypes.void [21, 12]
23 Ops.AFTER dtypes.f32 [5, 22]
24 Ops.INDEX dtypes.f32 [23, 3]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.STORE dtypes.void [4, 25]
27 Ops.SINK dtypes.void [26] KernelInfo(name="r_p2", optimized=True)
28 Ops.CONST dtypes.weakint [] 24
29 Ops.PARAM dtypes.u8 [28] ParamArg(slot=0, dtype=dtypes.u8, name="args")
30 Ops.BITCAST dtypes.u64 [29] dtypes.u64
31 Ops.INDEX dtypes.u64 [30, 3]
32 Ops.LOAD dtypes.u64 [31]
33 Ops.REFPARAM dtypes.f32 [0, 32] ParamArg(slot=0, dtype=dtypes.f32)
34 Ops.INDEX dtypes.f32 [33, 3]
35 Ops.BITCAST dtypes.i32 [29] dtypes.i32
36 Ops.CONST dtypes.weakint [] 4
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.INDEX dtypes.i32 [35, 37]
39 Ops.LOAD dtypes.i32 [38]
40 Ops.RANGE dtypes.i32 [39] (AxisType.WEAK, 0)
41 Ops.AFTER dtypes.f32 [5, 9, 40]
42 Ops.INDEX dtypes.f32 [41, 3]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.CAST dtypes.i32 [0] dtypes.i32
45 Ops.INDEX dtypes.u64 [30, 44]
46 Ops.LOAD dtypes.u64 [45]
47 Ops.REFPARAM dtypes.f32 [16, 46] ParamArg(slot=1, dtype=dtypes.f32)
48 Ops.INDEX dtypes.f32 [47, 40]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.ADD dtypes.f32 [43, 49]
51 Ops.STORE dtypes.void [42, 50]
52 Ops.END dtypes.void [51, 40]
53 Ops.AFTER dtypes.f32 [5, 52]
54 Ops.INDEX dtypes.f32 [53, 3]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.STORE dtypes.void [34, 55]
57 Ops.MUL dtypes.i32 [0, 11]
58 Ops.MUL dtypes.i32 [36, 57]
59 Ops.ADD dtypes.i32 [2, 58]
60 Ops.ADD dtypes.i32 [59, 36]
61 Ops.MUL dtypes.i32 [36, 11]
62 Ops.ADD dtypes.i32 [2, 61]
63 Ops.ADD dtypes.i32 [62, 36]
64 Ops.SINK dtypes.void [56] KernelInfo(name="r_p2", estimates=Estimates(ops=%11, lds=%60, mem=%63), optimized=True)
65 Ops.LINEAR dtypes.void [28, 29, 0, 5, 35, 36, 37, 38, 39, 30, 44, 45, 46, 2, 3, 6, 7, 8, 16, 47, 9, 40, 41, 42, 43, 48, 49, 50, 51, 52, 31, 32, 53, 54, 55, 33, 34, 56, 64]
66 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_p2(unsigned char* restrict args_24) {\n  float buf0[1];\n  int val0 = (*(((int*)(args_24))+4));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  *(buf0+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    float val2 = (*(((float*)(val1))+Lidx0));\n    *(buf0+0) = ((*(buf0+0))+val2);\n  }\n  unsigned long val3 = (*(((unsigned long*)(args_24))+0));\n  *(((float*)(val3))+0) = (*(buf0+0));\n}\n"
67 Ops.PROGRAM dtypes.void [64, 65, 66] ProgramInfo(params=(%1, %17, %11), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
68 Ops.SINK dtypes.void [27, 67]

