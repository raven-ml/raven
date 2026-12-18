# tolk D80 D141 D151 golden=99e2339688eb9f2129c0ace8f115378d
0 Ops.CONST dtypes.weakint [] 10
1 Ops.CONST dtypes.weakint [] 32
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.BITCAST dtypes.i32 [2] dtypes.i32
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CONST dtypes.weakint [] 5
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.i32 [9, 15]
17 Ops.LOAD dtypes.i32 [16]
18 Ops.SUB dtypes.i32 [17, 13]
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 0)
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.INDEX dtypes.f32 [8, 20]
22 Ops.CONST dtypes.weakint [] 110
23 Ops.CONST dtypes.weakint [] 1
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.u64 [3, 24]
26 Ops.LOAD dtypes.u64 [25]
27 Ops.REFPARAM dtypes.f32 [22, 26] ParamArg(slot=2, dtype=dtypes.f32)
28 Ops.CONST dtypes.weakint [] 11
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.MUL dtypes.i32 [20, 29]
31 Ops.ADD dtypes.i32 [30, 24]
32 Ops.INDEX dtypes.f32 [27, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.CONST dtypes.weakfloat [] 1.0
35 Ops.CAST dtypes.f32 [34] dtypes.f32
36 Ops.ADD dtypes.f32 [33, 35]
37 Ops.STORE dtypes.void [21, 36]
38 Ops.END dtypes.void [37, 19]
39 Ops.STACK dtypes.void []
40 Ops.PARAM dtypes.i32 [39] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
41 Ops.SUB dtypes.i32 [40, 4]
42 Ops.CONST dtypes.weakint [] 8
43 Ops.MUL dtypes.i32 [41, 42]
44 Ops.SINK dtypes.void [38] KernelInfo(name="E_p1", estimates=Estimates(ops=%41, lds=%43, mem=%43), optimized=True, split=(%40, 3, 4))
45 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 23, 24, 25, 26, 0, 8, 18, 22, 27, 28, 29, 34, 35, 19, 20, 30, 31, 32, 33, 21, 36, 37, 38, 44]
46 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+((alu0*11)+1)));\n    *(((float*)(val0))+alu0) = (val4+1.0f);\n  }\n}\n"
47 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+((alu0*11)+1)));\n    *(((float*)(val0))+alu0) = (val4+1.0f);\n  }\n}\n"
48 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
49 Ops.PARAM dtypes.f32 [22] ParamArg(slot=2, dtype=dtypes.f32)
50 Ops.PARAM dtypes.i32 [39] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
51 Ops.PARAM dtypes.i32 [39] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
52 Ops.PROGRAM dtypes.void [44, 45, 46, 47] ProgramInfo(global_size=(%40, 1, 1), params=(%48, %49, %50, %51), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
53 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
54 Ops.PARAM dtypes.weakint [39] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
55 Ops.PARAM dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
56 Ops.CALL dtypes.void [52, 53, 54, 55] CallInfo()
57 Ops.LINEAR dtypes.void [56]

