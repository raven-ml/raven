# tolk D80 D141 D151 golden=505cc199263d639bf191e4132cc82692
0 Ops.CONST dtypes.weakint [] 30
1 Ops.CONST dtypes.weakint [] 32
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
16 Ops.CONST dtypes.weakint [] 4
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.i32 [15, 17]
19 Ops.LOAD dtypes.i32 [18]
20 Ops.CONST dtypes.weakint [] 5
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
37 Ops.CONST dtypes.weakfloat [] 1.0
38 Ops.CAST dtypes.f32 [37] dtypes.f32
39 Ops.ADD dtypes.f32 [36, 38]
40 Ops.STORE dtypes.void [29, 39]
41 Ops.END dtypes.void [40, 26]
42 Ops.END dtypes.void [41, 11]
43 Ops.STACK dtypes.void []
44 Ops.PARAM dtypes.i32 [43] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
45 Ops.SUB dtypes.i32 [44, 4]
46 Ops.MUL dtypes.i32 [9, 45]
47 Ops.CONST dtypes.weakint [] 24
48 Ops.MUL dtypes.i32 [45, 47]
49 Ops.SINK dtypes.void [42] KernelInfo(name="E_3_p1", estimates=Estimates(ops=%46, lds=%48, mem=%48), optimized=True, split=(%44, 3, 4))
50 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 18, 19, 20, 21, 22, 23, 30, 31, 32, 33, 0, 8, 9, 10, 12, 13, 24, 34, 37, 38, 11, 14, 25, 26, 27, 28, 35, 36, 29, 39, 40, 41, 42, 49]
51 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_3_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu0 = ((Lidx0*10)+(val1+Lidx1));\n      float val4 = (*(((float*)(val3))+alu0));\n      *(((float*)(val0))+alu0) = (val4+1.0f);\n    }\n  }\n}\n"
52 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_3_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu0 = ((Lidx0*10)+(val1+Lidx1));\n      float val4 = (*(((float*)(val3))+alu0));\n      *(((float*)(val0))+alu0) = (val4+1.0f);\n    }\n  }\n}\n"
53 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
54 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
55 Ops.PARAM dtypes.i32 [43] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
56 Ops.PARAM dtypes.i32 [43] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
57 Ops.PROGRAM dtypes.void [49, 50, 51, 52] ProgramInfo(global_size=(%44, 1, 1), params=(%53, %54, %55, %56), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
58 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
59 Ops.PARAM dtypes.weakint [43] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
60 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
61 Ops.CALL dtypes.void [57, 58, 59, 60] CallInfo()
62 Ops.LINEAR dtypes.void [61]

