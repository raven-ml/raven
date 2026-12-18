# tolk D80 D141 D151 golden=0cafe7f21c2041248e40c80b483d7c0e
0 Ops.CONST dtypes.weakint [] 3
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
3 Ops.STORE dtypes.void [1, 2]
4 Ops.CONST dtypes.weakint [] 256
5 Ops.ALLOC dtypes.i8 [4] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CONST dtypes.weakint [] 12
8 Ops.SHRINK dtypes.i8 [5, 6, 7]
9 Ops.BITCAST dtypes.i32 [8] dtypes.i32
10 Ops.EXTERN dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, device="PYTHON")
11 Ops.CALL dtypes.void [3, 9, 10] CallInfo()
12 Ops.CONST dtypes.weakint [] 40
13 Ops.PARAM dtypes.u8 [12] ParamArg(slot=0, dtype=dtypes.u8, name="args")
14 Ops.BITCAST dtypes.u64 [13] dtypes.u64
15 Ops.CAST dtypes.i32 [6] dtypes.i32
16 Ops.INDEX dtypes.u64 [14, 15]
17 Ops.LOAD dtypes.u64 [16]
18 Ops.REFPARAM dtypes.f32 [0, 17] ParamArg(slot=0, dtype=dtypes.f32)
19 Ops.BITCAST dtypes.i32 [13] dtypes.i32
20 Ops.CONST dtypes.weakint [] 6
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.i32 [19, 21]
23 Ops.LOAD dtypes.i32 [22]
24 Ops.CONST dtypes.weakint [] 7
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.i32 [19, 25]
27 Ops.LOAD dtypes.i32 [26]
28 Ops.SUB dtypes.i32 [27, 23]
29 Ops.RANGE dtypes.i32 [28] (AxisType.WEAK, 0)
30 Ops.ADD dtypes.i32 [23, 29]
31 Ops.INDEX dtypes.f32 [18, 30]
32 Ops.CONST dtypes.weakint [] 1
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.INDEX dtypes.u64 [14, 33]
35 Ops.LOAD dtypes.u64 [34]
36 Ops.REFPARAM dtypes.f32 [0, 35] ParamArg(slot=1, dtype=dtypes.f32)
37 Ops.INDEX dtypes.f32 [36, 30]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.CONST dtypes.weakint [] 2
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.INDEX dtypes.u64 [14, 40]
42 Ops.LOAD dtypes.u64 [41]
43 Ops.REFPARAM dtypes.i32 [0, 42] ParamArg(slot=2, dtype=dtypes.i32)
44 Ops.INDEX dtypes.i32 [43, 30]
45 Ops.LOAD dtypes.i32 [44]
46 Ops.CAST dtypes.f32 [45] dtypes.f32
47 Ops.ADD dtypes.f32 [38, 46]
48 Ops.STORE dtypes.void [31, 47]
49 Ops.END dtypes.void [48, 29]
50 Ops.SINK dtypes.void [49] KernelInfo(name="E_3", estimates=Estimates(ops=3, lds=36, mem=36), optimized=True, split=(3, 3, 4))
51 Ops.LINEAR dtypes.void [12, 13, 14, 6, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 32, 33, 34, 35, 39, 40, 41, 42, 0, 18, 28, 36, 43, 29, 30, 37, 38, 44, 45, 31, 46, 47, 48, 49, 50]
52 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_3(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val5 = (*(((float*)(val3))+alu0));\n    int val6 = (*(((int*)(val4))+alu0));\n    *(((float*)(val0))+alu0) = (val5+((float)(val6)));\n  }\n}\n"
53 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_3(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val5 = (*(((float*)(val3))+alu0));\n    int val6 = (*(((int*)(val4))+alu0));\n    *(((float*)(val0))+alu0) = (val5+((float)(val6)));\n  }\n}\n"
54 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
55 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
56 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32)
57 Ops.STACK dtypes.void []
58 Ops.PARAM dtypes.i32 [57] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 3), name="block_lo", addrspace=AddrSpace.ALU)
59 Ops.PARAM dtypes.i32 [57] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 3), name="block_hi", addrspace=AddrSpace.ALU)
60 Ops.PROGRAM dtypes.void [50, 51, 52, 53] ProgramInfo(global_size=(3, 1, 1), params=(%54, %55, %56, %58, %59), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
61 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
62 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
63 Ops.CALL dtypes.void [60, 61, 62, 9] CallInfo()
64 Ops.LINEAR dtypes.void [11, 63]

