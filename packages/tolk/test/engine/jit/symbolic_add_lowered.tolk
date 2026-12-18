# tolk D80 D141 D151 golden=8a0e967e9ade7c8061385ef8fb8aa21d
0 Ops.CONST dtypes.weakint [] 30
1 Ops.CONST dtypes.weakint [] 40
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] 3
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.RANGE dtypes.i32 [10] (AxisType.WEAK, 0)
12 Ops.CONST dtypes.weakint [] 10
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.MUL dtypes.i32 [11, 13]
15 Ops.BITCAST dtypes.i32 [2] dtypes.i32
16 Ops.CONST dtypes.weakint [] 6
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.i32 [15, 17]
19 Ops.LOAD dtypes.i32 [18]
20 Ops.CONST dtypes.weakint [] 7
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.i32 [15, 21]
23 Ops.LOAD dtypes.i32 [22]
24 Ops.SUB dtypes.i32 [23, 19]
25 Ops.AFTER dtypes.i32 [24, 11]
26 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 1)
27 Ops.ADD dtypes.i32 [19, 26]
28 Ops.ADD dtypes.i32 [14, 27]
29 Ops.INDEX dtypes.f32 [8, 28]
30 Ops.CONST dtypes.weakint [] 1
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.INDEX dtypes.u64 [3, 31]
33 Ops.LOAD dtypes.u64 [32]
34 Ops.REFPARAM dtypes.f32 [0, 33] ParamArg(slot=2, dtype=dtypes.f32)
35 Ops.INDEX dtypes.f32 [34, 28]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.CONST dtypes.weakint [] 2
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.INDEX dtypes.u64 [3, 38]
40 Ops.LOAD dtypes.u64 [39]
41 Ops.REFPARAM dtypes.f32 [0, 40] ParamArg(slot=3, dtype=dtypes.f32)
42 Ops.INDEX dtypes.f32 [41, 28]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.ADD dtypes.f32 [36, 43]
45 Ops.STORE dtypes.void [29, 44]
46 Ops.END dtypes.void [45, 26]
47 Ops.END dtypes.void [46, 11]
48 Ops.STACK dtypes.void []
49 Ops.PARAM dtypes.i32 [48] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
50 Ops.SUB dtypes.i32 [49, 4]
51 Ops.MUL dtypes.i32 [9, 50]
52 Ops.CONST dtypes.weakint [] 36
53 Ops.MUL dtypes.i32 [50, 52]
54 Ops.SINK dtypes.void [47] KernelInfo(name="E_3_p1", estimates=Estimates(ops=%51, lds=%53, mem=%53), optimized=True, split=(%49, 4, 5))
55 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 18, 19, 20, 21, 22, 23, 30, 31, 32, 33, 37, 38, 39, 40, 0, 8, 9, 10, 12, 13, 24, 34, 41, 11, 14, 25, 26, 27, 28, 35, 36, 42, 43, 29, 44, 45, 46, 47, 54]
56 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_3_p1(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu0 = ((Lidx0*10)+(val1+Lidx1));\n      float val5 = (*(((float*)(val3))+alu0));\n      float val6 = (*(((float*)(val4))+alu0));\n      *(((float*)(val0))+alu0) = (val5+val6);\n    }\n  }\n}\n"
57 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_3_p1(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu0 = ((Lidx0*10)+(val1+Lidx1));\n      float val5 = (*(((float*)(val3))+alu0));\n      float val6 = (*(((float*)(val4))+alu0));\n      *(((float*)(val0))+alu0) = (val5+val6);\n    }\n  }\n}\n"
58 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
59 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
60 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
61 Ops.PARAM dtypes.i32 [48] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
62 Ops.PARAM dtypes.i32 [48] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
63 Ops.PROGRAM dtypes.void [54, 55, 56, 57] ProgramInfo(global_size=(%49, 1, 1), params=(%58, %59, %60, %61, %62), globals=(0, 2, 3), outs=(0,), ins=(2, 3), target=Target(device="CPU", arch="x86_64,x86-64"))
64 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
65 Ops.PARAM dtypes.weakint [48] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
66 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
67 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
68 Ops.CALL dtypes.void [63, 64, 65, 66, 67] CallInfo()
69 Ops.LINEAR dtypes.void [68]

