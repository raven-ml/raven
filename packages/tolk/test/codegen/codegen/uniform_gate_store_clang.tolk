# tolk D151 golden=44b8e072d81aa11328929292176b7258
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 5
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.RANGE dtypes.i32 [3] (AxisType.LOOP, 0)
5 Ops.INDEX dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 1
7 Ops.BUFFER dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
8 Ops.AFTER dtypes.f32 [7, 4]
9 Ops.CONST dtypes.weakint [] 0
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.INDEX dtypes.f32 [8, 10]
12 Ops.CONST dtypes.weakfloat [] 0.0
13 Ops.CAST dtypes.f32 [12] dtypes.f32
14 Ops.STORE dtypes.void [11, 13]
15 Ops.CONST dtypes.weakint [] 32
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.AFTER dtypes.i32 [16, 4]
18 Ops.RANGE dtypes.i32 [17] (AxisType.WEAK, 1)
19 Ops.AFTER dtypes.f32 [7, 14, 18]
20 Ops.INDEX dtypes.f32 [19, 10]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.CONST dtypes.weakint [] 256
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32)
24 Ops.SHL dtypes.i32 [4, 3]
25 Ops.ADD dtypes.i32 [24, 18]
26 Ops.INDEX dtypes.f32 [23, 25]
27 Ops.LOAD dtypes.f32 [26]
28 Ops.ADD dtypes.f32 [21, 27]
29 Ops.STORE dtypes.void [20, 28]
30 Ops.END dtypes.void [29, 18]
31 Ops.AFTER dtypes.f32 [7, 30]
32 Ops.INDEX dtypes.f32 [31, 10]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.STORE dtypes.void [5, 33]
35 Ops.END dtypes.void [34, 4]
36 Ops.SINK dtypes.void [35] KernelInfo(name="uniform_gate_store", optimized=True)
37 Ops.CONST dtypes.weakint [] 16
38 Ops.PARAM dtypes.u8 [37] ParamArg(slot=0, dtype=dtypes.u8, name="args")
39 Ops.BITCAST dtypes.u64 [38] dtypes.u64
40 Ops.CAST dtypes.i32 [6] dtypes.i32
41 Ops.INDEX dtypes.u64 [39, 40]
42 Ops.LOAD dtypes.u64 [41]
43 Ops.REFPARAM dtypes.f32 [0, 42] ParamArg(slot=1, dtype=dtypes.f32)
44 Ops.INDEX dtypes.f32 [43, 4]
45 Ops.INDEX dtypes.u64 [39, 10]
46 Ops.LOAD dtypes.u64 [45]
47 Ops.REFPARAM dtypes.f32 [22, 46] ParamArg(slot=0, dtype=dtypes.f32)
48 Ops.INDEX dtypes.f32 [47, 25]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.ADD dtypes.f32 [21, 49]
51 Ops.STORE dtypes.void [20, 50]
52 Ops.END dtypes.void [51, 18]
53 Ops.AFTER dtypes.f32 [7, 52]
54 Ops.INDEX dtypes.f32 [53, 10]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.STORE dtypes.void [44, 55]
57 Ops.END dtypes.void [56, 4]
58 Ops.SINK dtypes.void [57] KernelInfo(name="uniform_gate_store", estimates=Estimates(ops=160, lds=660, mem=660), optimized=True)
59 Ops.LINEAR dtypes.void [37, 38, 6, 7, 39, 40, 41, 42, 9, 10, 45, 46, 0, 43, 2, 3, 12, 13, 15, 16, 22, 47, 4, 8, 11, 17, 24, 14, 18, 19, 20, 21, 25, 48, 49, 50, 51, 52, 53, 54, 55, 44, 56, 57, 58]
60 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void uniform_gate_store(unsigned char* restrict args_16) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_16))+1));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+0));\n  for (int Lidx0 = 0; Lidx0 < 5; Lidx0++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx1 = 0; Lidx1 < 32; Lidx1++) {\n      float val2 = (*(((float*)(val1))+((Lidx0<<5)+Lidx1)));\n      *(buf0+0) = ((*(buf0+0))+val2);\n    }\n    *(((float*)(val0))+Lidx0) = (*(buf0+0));\n  }\n}\n"
61 Ops.PROGRAM dtypes.void [58, 59, 60] ProgramInfo(params=(%23, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
62 Ops.SINK dtypes.void [36, 61]

