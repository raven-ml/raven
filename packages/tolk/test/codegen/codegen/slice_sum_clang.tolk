# tolk D80 D151 D743 golden=3bd6ad482f07d38b385097789c57a7de
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.i32 [2] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 8), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [2] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 8), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.INDEX dtypes.f32 [1, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.AFTER dtypes.f32 [10, 7]
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.INDEX dtypes.f32 [11, 13]
15 Ops.CONST dtypes.weakfloat [] 0.0
16 Ops.CAST dtypes.f32 [15] dtypes.f32
17 Ops.STORE dtypes.void [14, 16]
18 Ops.AFTER dtypes.f32 [11, 17]
19 Ops.INDEX dtypes.f32 [18, 13]
20 Ops.CONST dtypes.weakint [] 16
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.AFTER dtypes.i32 [21, 6]
23 Ops.RANGE dtypes.i32 [22] (AxisType.LOOP, 1)
24 Ops.AFTER dtypes.f32 [18, 23]
25 Ops.INDEX dtypes.f32 [24, 13]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.CONST dtypes.weakint [] 128
28 Ops.PARAM dtypes.f32 [27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.CONST dtypes.weakint [] 4
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.SHL dtypes.i32 [7, 30]
32 Ops.ADD dtypes.i32 [23, 31]
33 Ops.INDEX dtypes.f32 [28, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.ADD dtypes.f32 [26, 34]
36 Ops.STORE dtypes.void [19, 35]
37 Ops.END dtypes.void [36, 23]
38 Ops.AFTER dtypes.f32 [18, 37]
39 Ops.INDEX dtypes.f32 [38, 13]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.STORE dtypes.void [8, 40]
42 Ops.END dtypes.void [41, 6]
43 Ops.SINK dtypes.void [1, 42] KernelInfo(name="slice_sum_8_16", optimized=True, split=(8, 2, 3))
44 Ops.CONST dtypes.weakint [] 32
45 Ops.PARAM dtypes.u8 [44] ParamArg(slot=0, dtype=dtypes.u8, name="args")
46 Ops.BITCAST dtypes.u64 [45] dtypes.u64
47 Ops.INDEX dtypes.u64 [46, 13]
48 Ops.LOAD dtypes.u64 [47]
49 Ops.REFPARAM dtypes.f32 [0, 48] ParamArg(slot=0, dtype=dtypes.f32)
50 Ops.BITCAST dtypes.i32 [45] dtypes.i32
51 Ops.INDEX dtypes.i32 [50, 30]
52 Ops.LOAD dtypes.i32 [51]
53 Ops.CONST dtypes.weakint [] 5
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.INDEX dtypes.i32 [50, 54]
56 Ops.LOAD dtypes.i32 [55]
57 Ops.SUB dtypes.i32 [56, 52]
58 Ops.RANGE dtypes.i32 [57] (AxisType.WEAK, 0)
59 Ops.ADD dtypes.i32 [52, 58]
60 Ops.INDEX dtypes.f32 [49, 59]
61 Ops.AFTER dtypes.f32 [10, 59]
62 Ops.INDEX dtypes.f32 [61, 13]
63 Ops.STORE dtypes.void [62, 16]
64 Ops.AFTER dtypes.f32 [61, 63]
65 Ops.INDEX dtypes.f32 [64, 13]
66 Ops.AFTER dtypes.i32 [21, 58]
67 Ops.RANGE dtypes.i32 [66] (AxisType.LOOP, 1)
68 Ops.AFTER dtypes.f32 [64, 67]
69 Ops.INDEX dtypes.f32 [68, 13]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.CAST dtypes.i32 [9] dtypes.i32
72 Ops.INDEX dtypes.u64 [46, 71]
73 Ops.LOAD dtypes.u64 [72]
74 Ops.REFPARAM dtypes.f32 [27, 73] ParamArg(slot=1, dtype=dtypes.f32)
75 Ops.SHL dtypes.i32 [59, 30]
76 Ops.ADD dtypes.i32 [67, 75]
77 Ops.INDEX dtypes.f32 [74, 76]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.ADD dtypes.f32 [70, 78]
80 Ops.STORE dtypes.void [65, 79]
81 Ops.END dtypes.void [80, 67]
82 Ops.AFTER dtypes.f32 [64, 81]
83 Ops.INDEX dtypes.f32 [82, 13]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.STORE dtypes.void [60, 84]
86 Ops.END dtypes.void [85, 58]
87 Ops.SINK dtypes.void [49, 86] KernelInfo(name="slice_sum_8_16", estimates=Estimates(ops=128, lds=544, mem=544), optimized=True, split=(8, 2, 3))
88 Ops.LINEAR dtypes.void [44, 45, 9, 10, 46, 12, 13, 47, 48, 50, 29, 30, 51, 52, 53, 54, 55, 56, 71, 72, 73, 0, 49, 57, 15, 16, 20, 21, 27, 74, 58, 59, 61, 62, 63, 64, 65, 66, 75, 67, 68, 69, 70, 76, 77, 78, 79, 80, 81, 82, 83, 84, 60, 85, 86, 87]
89 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void slice_sum_8_16(unsigned char* restrict args_32) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    *(buf0+0) = 0.0f;\n    for (int Lidx1 = 0; Lidx1 < 16; Lidx1++) {\n      float val4 = (*(((float*)(val3))+(Lidx1+(alu0<<4))));\n      *(buf0+0) = ((*(buf0+0))+val4);\n    }\n    *(((float*)(val0))+alu0) = (*(buf0+0));\n  }\n}\n"
90 Ops.PROGRAM dtypes.void [87, 88, 89] ProgramInfo(global_size=(8, 1, 1), params=(%1, %28, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
91 Ops.SINK dtypes.void [43, 90]

