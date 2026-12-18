# tolk D141 D151 golden=35f08e752312c38b74ed8134670ef802
0 Ops.CONST dtypes.weakint [] 1
1 Ops.CONST dtypes.weakint [] 24
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.INDEX dtypes.f32 [8, 5]
10 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.INDEX dtypes.f32 [10, 5]
12 Ops.CONST dtypes.weakfloat [] 0.0
13 Ops.CAST dtypes.f32 [12] dtypes.f32
14 Ops.STORE dtypes.void [11, 13]
15 Ops.BITCAST dtypes.i32 [2] dtypes.i32
16 Ops.CONST dtypes.weakint [] 4
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.i32 [15, 17]
19 Ops.LOAD dtypes.i32 [18]
20 Ops.RANGE dtypes.i32 [19] (AxisType.WEAK, 0)
21 Ops.AFTER dtypes.f32 [10, 14, 20]
22 Ops.INDEX dtypes.f32 [21, 5]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.CONST dtypes.weakint [] 10
25 Ops.CAST dtypes.i32 [0] dtypes.i32
26 Ops.INDEX dtypes.u64 [3, 25]
27 Ops.LOAD dtypes.u64 [26]
28 Ops.REFPARAM dtypes.f32 [24, 27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.INDEX dtypes.f32 [28, 20]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.ADD dtypes.f32 [23, 30]
32 Ops.STORE dtypes.void [22, 31]
33 Ops.END dtypes.void [32, 20]
34 Ops.AFTER dtypes.f32 [10, 33]
35 Ops.INDEX dtypes.f32 [34, 5]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.STORE dtypes.void [9, 36]
38 Ops.STACK dtypes.void []
39 Ops.PARAM dtypes.i32 [38] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
40 Ops.MUL dtypes.i32 [0, 39]
41 Ops.MUL dtypes.i32 [16, 40]
42 Ops.ADD dtypes.i32 [4, 41]
43 Ops.ADD dtypes.i32 [42, 16]
44 Ops.MUL dtypes.i32 [16, 39]
45 Ops.ADD dtypes.i32 [4, 44]
46 Ops.ADD dtypes.i32 [45, 16]
47 Ops.SINK dtypes.void [37] KernelInfo(name="r_p2", estimates=Estimates(ops=%39, lds=%43, mem=%46), optimized=True)
48 Ops.LINEAR dtypes.void [1, 2, 0, 10, 15, 16, 17, 18, 19, 3, 25, 26, 27, 4, 5, 11, 12, 13, 24, 28, 14, 20, 21, 22, 23, 29, 30, 31, 32, 33, 6, 7, 34, 35, 36, 8, 9, 37, 47]
49 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_p2(unsigned char* restrict args_24) {\n  float buf0[1];\n  int val0 = (*(((int*)(args_24))+4));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  *(buf0+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    float val2 = (*(((float*)(val1))+Lidx0));\n    *(buf0+0) = ((*(buf0+0))+val2);\n  }\n  unsigned long val3 = (*(((unsigned long*)(args_24))+0));\n  *(((float*)(val3))+0) = (*(buf0+0));\n}\n"
50 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void r_p2(unsigned char* restrict args_24) {\n  float buf0[1];\n  int val0 = (*(((int*)(args_24))+4));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+1));\n  *(buf0+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < val0; Lidx0++) {\n    float val2 = (*(((float*)(val1))+Lidx0));\n    *(buf0+0) = ((*(buf0+0))+val2);\n  }\n  unsigned long val3 = (*(((unsigned long*)(args_24))+0));\n  *(((float*)(val3))+0) = (*(buf0+0));\n}\n"
51 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
52 Ops.PARAM dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32)
53 Ops.PROGRAM dtypes.void [47, 48, 49, 50] ProgramInfo(params=(%51, %52, %39), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
54 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
55 Ops.PARAM dtypes.f32 [24] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
56 Ops.PARAM dtypes.weakint [38] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
57 Ops.CALL dtypes.void [53, 54, 55, 56] CallInfo()
58 Ops.LINEAR dtypes.void [57]

