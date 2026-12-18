# tolk D80 D141 D151 golden=e29205fb59be2653e210a63959f1a9b5
0 Ops.CONST dtypes.weakint [] 10
1 Ops.CONST dtypes.weakint [] 48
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
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 1)
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.INDEX dtypes.f32 [8, 20]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.BUFFER dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
24 Ops.AFTER dtypes.f32 [23, 20]
25 Ops.INDEX dtypes.f32 [24, 5]
26 Ops.CONST dtypes.weakfloat [] 0.0
27 Ops.CAST dtypes.f32 [26] dtypes.f32
28 Ops.STORE dtypes.void [25, 27]
29 Ops.CONST dtypes.weakint [] 4
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.INDEX dtypes.i32 [9, 30]
32 Ops.LOAD dtypes.i32 [31]
33 Ops.AFTER dtypes.i32 [32, 19]
34 Ops.RANGE dtypes.i32 [33] (AxisType.WEAK, 0)
35 Ops.AFTER dtypes.f32 [23, 28, 34]
36 Ops.INDEX dtypes.f32 [35, 5]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.CONST dtypes.weakint [] 100
39 Ops.CAST dtypes.i32 [22] dtypes.i32
40 Ops.INDEX dtypes.u64 [3, 39]
41 Ops.LOAD dtypes.u64 [40]
42 Ops.REFPARAM dtypes.f32 [38, 41] ParamArg(slot=2, dtype=dtypes.f32)
43 Ops.CAST dtypes.i32 [0] dtypes.i32
44 Ops.MUL dtypes.i32 [20, 43]
45 Ops.ADD dtypes.i32 [44, 34]
46 Ops.INDEX dtypes.f32 [42, 45]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.ADD dtypes.f32 [37, 47]
49 Ops.STORE dtypes.void [36, 48]
50 Ops.END dtypes.void [49, 34]
51 Ops.AFTER dtypes.f32 [23, 50]
52 Ops.INDEX dtypes.f32 [51, 5]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.CONST dtypes.weakfloat [] 1.0
55 Ops.CAST dtypes.f32 [54] dtypes.f32
56 Ops.CONST dtypes.weakint [] 5
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.INDEX dtypes.i32 [9, 57]
59 Ops.LOAD dtypes.i32 [58]
60 Ops.CAST dtypes.f32 [59] dtypes.f32
61 Ops.FDIV dtypes.f32 [55, 60]
62 Ops.MUL dtypes.f32 [53, 61]
63 Ops.STORE dtypes.void [21, 62]
64 Ops.END dtypes.void [63, 19]
65 Ops.STACK dtypes.void []
66 Ops.PARAM dtypes.i32 [65] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
67 Ops.SUB dtypes.i32 [66, 4]
68 Ops.PARAM dtypes.i32 [65] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
69 Ops.MUL dtypes.i32 [67, 68]
70 Ops.ADD dtypes.i32 [69, 67]
71 Ops.ADD dtypes.i32 [70, 22]
72 Ops.MUL dtypes.i32 [29, 69]
73 Ops.MUL dtypes.i32 [29, 67]
74 Ops.ADD dtypes.i32 [72, 73]
75 Ops.SINK dtypes.void [64] KernelInfo(name="r_p1_p3", estimates=Estimates(ops=%71, lds=%74, mem=%74), optimized=True, split=(%66, 5, 6))
76 Ops.LINEAR dtypes.void [1, 2, 22, 23, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 29, 30, 31, 32, 39, 40, 41, 56, 57, 58, 59, 0, 8, 18, 26, 27, 38, 42, 43, 54, 55, 60, 61, 19, 20, 24, 25, 33, 44, 28, 34, 35, 36, 37, 45, 46, 47, 48, 49, 50, 51, 52, 53, 21, 62, 63, 64, 75]
77 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_p1_p3(unsigned char* restrict args_48) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+6));\n  int val2 = (*(((int*)(args_48))+7));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  int val5 = (*(((int*)(args_48))+5));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    *(buf0+0) = 0.0f;\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val6 = (*(((float*)(val4))+((alu0*10)+Lidx0)));\n      *(buf0+0) = ((*(buf0+0))+val6);\n    }\n    *(((float*)(val0))+alu0) = ((*(buf0+0))*(1.0f/((float)(val5))));\n  }\n}\n"
78 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void r_p1_p3(unsigned char* restrict args_48) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+6));\n  int val2 = (*(((int*)(args_48))+7));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  int val5 = (*(((int*)(args_48))+5));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    *(buf0+0) = 0.0f;\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val6 = (*(((float*)(val4))+((alu0*10)+Lidx0)));\n      *(buf0+0) = ((*(buf0+0))+val6);\n    }\n    *(((float*)(val0))+alu0) = ((*(buf0+0))*(1.0f/((float)(val5))));\n  }\n}\n"
79 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
80 Ops.PARAM dtypes.f32 [38] ParamArg(slot=2, dtype=dtypes.f32)
81 Ops.PARAM dtypes.i32 [65] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
82 Ops.PARAM dtypes.i32 [65] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
83 Ops.PARAM dtypes.i32 [65] ParamArg(slot=6, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
84 Ops.PROGRAM dtypes.void [75, 76, 77, 78] ProgramInfo(global_size=(%66, 1, 1), params=(%79, %80, %68, %81, %82, %83), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
85 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
86 Ops.PARAM dtypes.weakint [65] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
87 Ops.PARAM dtypes.f32 [38] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
88 Ops.PARAM dtypes.weakint [65] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="j", addrspace=AddrSpace.ALU)
89 Ops.CALL dtypes.void [84, 85, 86, 87, 88, 88] CallInfo()
90 Ops.LINEAR dtypes.void [89]

