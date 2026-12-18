# tolk D80 D141 D151 golden=f873b305ee40c969a4a97fbd605e4f2a
0 Ops.CONST dtypes.weakint [] 100
1 Ops.CONST dtypes.weakint [] 40
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.BITCAST dtypes.i32 [2] dtypes.i32
10 Ops.CONST dtypes.weakint [] 6
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CONST dtypes.weakint [] 7
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.i32 [9, 15]
17 Ops.LOAD dtypes.i32 [16]
18 Ops.SUB dtypes.i32 [17, 13]
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 0)
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.CONST dtypes.weakint [] 10
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.MUL dtypes.i32 [20, 22]
24 Ops.CONST dtypes.weakint [] 2
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.i32 [9, 25]
27 Ops.LOAD dtypes.i32 [26]
28 Ops.AFTER dtypes.i32 [27, 19]
29 Ops.RANGE dtypes.i32 [28] (AxisType.WEAK, 1)
30 Ops.ADD dtypes.i32 [23, 29]
31 Ops.INDEX dtypes.f32 [8, 30]
32 Ops.INDEX dtypes.u64 [3, 25]
33 Ops.LOAD dtypes.u64 [32]
34 Ops.REFPARAM dtypes.f32 [0, 33] ParamArg(slot=3, dtype=dtypes.f32)
35 Ops.INDEX dtypes.f32 [34, 30]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.STORE dtypes.void [31, 36]
38 Ops.END dtypes.void [37, 29]
39 Ops.END dtypes.void [38, 19]
40 Ops.STACK dtypes.void []
41 Ops.PARAM dtypes.i32 [40] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
42 Ops.SUB dtypes.i32 [41, 4]
43 Ops.PARAM dtypes.i32 [40] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
44 Ops.MUL dtypes.i32 [42, 43]
45 Ops.CONST dtypes.weakint [] 8
46 Ops.MUL dtypes.i32 [44, 45]
47 Ops.SINK dtypes.void [39] KernelInfo(name="E_p1_p2", estimates=Estimates(lds=%46, mem=%46), optimized=True, split=(%41, 4, 5))
48 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 25, 26, 27, 32, 33, 0, 8, 18, 21, 22, 34, 19, 20, 23, 28, 29, 30, 35, 36, 31, 37, 38, 39, 47]
49 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_p1_p2(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  int val3 = (*(((int*)(args_40))+2));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < val3; Lidx1++) {\n      int alu0 = (((val1+Lidx0)*10)+Lidx1);\n      float val5 = (*(((float*)(val4))+alu0));\n      *(((float*)(val0))+alu0) = val5;\n    }\n  }\n}\n"
50 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_p1_p2(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  int val3 = (*(((int*)(args_40))+2));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < val3; Lidx1++) {\n      int alu0 = (((val1+Lidx0)*10)+Lidx1);\n      float val5 = (*(((float*)(val4))+alu0));\n      *(((float*)(val0))+alu0) = val5;\n    }\n  }\n}\n"
51 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
52 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
53 Ops.PARAM dtypes.i32 [40] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
54 Ops.PARAM dtypes.i32 [40] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
55 Ops.PROGRAM dtypes.void [47, 48, 49, 50] ProgramInfo(global_size=(%41, 1, 1), params=(%51, %43, %52, %53, %54), globals=(0, 3), outs=(0,), ins=(3,), target=Target(device="CPU", arch="x86_64,x86-64"))
56 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
57 Ops.PARAM dtypes.weakint [40] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
58 Ops.PARAM dtypes.weakint [40] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="j", addrspace=AddrSpace.ALU)
59 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
60 Ops.CALL dtypes.void [55, 56, 57, 58, 59] CallInfo()
61 Ops.LINEAR dtypes.void [60]

