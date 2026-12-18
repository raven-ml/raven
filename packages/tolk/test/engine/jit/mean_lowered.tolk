# tolk D80 D141 D151 golden=567245e1b048f59e3c39b1d118c68f97
0 Ops.CONST dtypes.weakint [] 30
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
22 Ops.CONST dtypes.weakint [] 1
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.INDEX dtypes.u64 [3, 23]
25 Ops.LOAD dtypes.u64 [24]
26 Ops.REFPARAM dtypes.f32 [0, 25] ParamArg(slot=2, dtype=dtypes.f32)
27 Ops.INDEX dtypes.f32 [26, 20]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.STORE dtypes.void [21, 28]
30 Ops.END dtypes.void [29, 19]
31 Ops.STACK dtypes.void []
32 Ops.PARAM dtypes.i32 [31] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
33 Ops.CONST dtypes.weakint [] 3
34 Ops.MUL dtypes.i32 [32, 33]
35 Ops.SUB dtypes.i32 [34, 4]
36 Ops.CONST dtypes.weakint [] 8
37 Ops.MUL dtypes.i32 [35, 36]
38 Ops.SINK dtypes.void [30] KernelInfo(name="E_(p1*3)", estimates=Estimates(lds=%37, mem=%37), optimized=True, split=(%34, 3, 4))
39 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 22, 23, 24, 25, 0, 8, 18, 26, 19, 20, 27, 28, 21, 29, 30, 38]
40 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_28p12A329(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = val4;\n  }\n}\n"
41 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_28p12A329(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = val4;\n  }\n}\n"
42 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
43 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
44 Ops.PARAM dtypes.i32 [31] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 30), name="block_lo", addrspace=AddrSpace.ALU)
45 Ops.PARAM dtypes.i32 [31] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 30), name="block_hi", addrspace=AddrSpace.ALU)
46 Ops.PROGRAM dtypes.void [38, 39, 40, 41] ProgramInfo(global_size=(%34, 1, 1), params=(%42, %43, %44, %45), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
47 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
48 Ops.PARAM dtypes.weakint [31] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
49 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
50 Ops.CALL dtypes.void [46, 47, 48, 49] CallInfo()
51 Ops.LINEAR dtypes.void [50]

